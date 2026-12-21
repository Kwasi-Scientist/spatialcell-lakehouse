"""Build and write Silver-layer Parquet tables from annotated AnnData objects.

This module preserves source identifiers, keeps sparse expression matrices
sparse by converting strictly nonzero entries via COO coordinates, and writes
an explicit marker-audit table separating panel membership from expression
values. No filesystem writes occur until :func:`write_silver_tables` is called.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from src.markers import CELLTYPE_MARKER_GENES, SPECIFIC_CELLTYPE_MARKER_GENES


MarkerDictionary = Mapping[str, Iterable[str]]

DEFAULT_SILVER_FILENAMES: dict[str, str] = {
    "observations": "obs.parquet",
    "variables": "var.parquet",
    "spatial_coordinates": "spatial_coordinates.parquet",
    "marker_expression": "marker_expression_long.parquet",
    "marker_audit": "marker_audit.parquet",
}


def build_obs_table(
    adata: AnnData,
    *,
    observation_id_column: str = "spot_id",
) -> pd.DataFrame:
    """Return one typed observation row per spot with an explicit key column.

    Does not mutate ``adata``. If ``observation_id_column`` already exists in
    ``adata.obs``, its values must be unique and non-null; otherwise the column
    is materialized from ``adata.obs_names``.
    """
    # Copy obs so downstream dtype coercion never mutates the caller's AnnData.
    _validate_adata_alignment(adata)
    obs_df = adata.obs.copy(deep=True)
    obs_names = pd.Series(
        [str(value) for value in adata.obs_names],
        index=obs_df.index,
        dtype="string",
    )

    # Prefer an explicit composite key column (e.g., "{sample_id}:{raw_barcode}")
    # when provided; otherwise materialize spot_id from obs_names.
    if observation_id_column in obs_df.columns:
        existing_ids = obs_df[observation_id_column].astype("string")
        if existing_ids.isna().any():
            raise ValueError(
                f"Observation ID column '{observation_id_column}' contains nulls"
            )
        if not existing_ids.is_unique:
            raise ValueError(
                f"Observation ID column '{observation_id_column}' must be unique"
            )
        obs_df[observation_id_column] = existing_ids
    else:
        # Enforce uniqueness on obs_names fallback too so repeated raw Visium barcodes
        # across tissue sections fail immediately rather than corrupting Silver joins.
        if obs_names.isna().any() or (obs_names.str.strip() == "").any():
            raise ValueError(
                "adata.obs_names contains null or empty observation identifiers"
            )
        if not obs_names.is_unique:
            raise ValueError(
                "adata.obs_names must be unique when observation_id_column "
                f"'{observation_id_column}' is not pre-populated; construct a "
                "composite spot_id (e.g., '{sample_id}:{raw_barcode}') first"
            )
        obs_df.insert(0, observation_id_column, obs_names)

    return obs_df.reset_index(drop=True)


def build_var_table(
    adata: AnnData,
    *,
    ensembl_id_column: str = "ensembl_id",
    cleaned_symbol_column: str = "gene_symbol",
    final_label_column: str = "var_name_base",
) -> pd.DataFrame:
    """Return one row per source feature with explicit symbol-mapping status.

    Never merges duplicated symbols. ``symbol_status`` distinguishes:
    - ``mapped``: non-null symbol occurring exactly once
    - ``ambiguous``: non-null symbol shared by two or more source features
    - ``missing_fallback``: null symbol falling back to the source identifier
    """
    _validate_adata_alignment(adata)
    for column in (ensembl_id_column, cleaned_symbol_column, final_label_column):
        if column not in adata.var.columns:
            raise KeyError(
                f"Required variable annotation column '{column}' missing from adata.var"
            )

    var_df = adata.var.copy(deep=True)
    var_df[ensembl_id_column] = var_df[ensembl_id_column].astype("string")
    var_df[cleaned_symbol_column] = var_df[cleaned_symbol_column].astype("string")
    var_df[final_label_column] = var_df[final_label_column].astype("string")

    if var_df[ensembl_id_column].isna().any():
        raise ValueError(f"Identifier column '{ensembl_id_column}' contains nulls")
    if not var_df[ensembl_id_column].is_unique:
        raise ValueError(f"Identifier column '{ensembl_id_column}' must be unique")

    # Count non-null gene symbols to detect many-to-one symbol collisions
    # without collapsing or discarding duplicate source features.
    symbol_counts = var_df[cleaned_symbol_column].dropna().value_counts()
    duplicated_symbols = set(symbol_counts[symbol_counts > 1].index.astype(str))

    is_missing = var_df[cleaned_symbol_column].isna()
    is_duplicated = (
        var_df[cleaned_symbol_column]
        .fillna("")
        .astype(str)
        .isin(duplicated_symbols)
    ) & ~is_missing

    # Assign explicit mapping provenance per feature row.
    status = np.where(
        is_missing,
        "missing_fallback",
        np.where(is_duplicated, "ambiguous", "mapped"),
    )

    var_df.insert(
        0,
        "var_name",
        pd.Series(
            [str(value) for value in adata.var_names],
            index=var_df.index,
            dtype="string",
        ),
    )
    var_df["symbol_status"] = pd.Series(status, index=var_df.index, dtype="string")
    var_df["is_symbol_duplicated"] = is_duplicated.astype(bool)

    return var_df.reset_index(drop=True)


def build_spatial_coordinates_table(
    adata: AnnData,
    *,
    spatial_key: str = "spatial",
    observation_id_column: str = "spot_id",
    units_status: str = "unspecified_source_units",
) -> pd.DataFrame:
    """Return one finite ``(spatial_x, spatial_y)`` pair per retained spot."""
    _validate_adata_alignment(adata)
    if spatial_key not in adata.obsm:
        raise KeyError(
            f"Spatial coordinates key '{spatial_key}' is missing from adata.obsm"
        )

    # Convert to float64 and keep only the first two columns (x, y) while verifying
    # no NaN/Inf coordinates can enter the Silver spatial table.
    coords = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
    if coords.ndim != 2 or coords.shape[0] != adata.n_obs or coords.shape[1] < 2:
        raise ValueError(
            f"Expected obsm['{spatial_key}'] shape ({adata.n_obs}, >=2), "
            f"got {coords.shape}"
        )

    xy = coords[:, :2]
    if not np.isfinite(xy).all():
        raise ValueError(
            f"Spatial coordinates in obsm['{spatial_key}'] contain non-finite values"
        )

    spot_ids = _extract_observation_ids(adata, observation_id_column)
    return pd.DataFrame(
        {
            observation_id_column: pd.Series(spot_ids, dtype="string"),
            "spatial_x": xy[:, 0],
            "spatial_y": xy[:, 1],
            "coordinate_key": pd.Series([spatial_key] * adata.n_obs, dtype="string"),
            "units_status": pd.Series([units_status] * adata.n_obs, dtype="string"),
        }
    )


def build_marker_expression_long_table(
    marker_adata: AnnData,
    *,
    observation_id_column: str = "spot_id",
    ensembl_id_column: str = "ensembl_id",
    cleaned_symbol_column: str = "gene_symbol",
    expression_source: str = "X",
) -> pd.DataFrame:
    """Convert nonzero marker expression values to long format without densifying.

    Requires a sparse expression matrix (CSR/CSC/COO) and emits only entries
    where ``value != 0``. Explicit stored zeros in sparse matrices are excluded.
    """
    _validate_adata_alignment(marker_adata)
    if marker_adata.X is None:
        raise ValueError("marker_adata.X must contain an expression matrix")
    if not sparse.issparse(marker_adata.X):
        raise TypeError(
            "marker_adata.X must be a SciPy sparse matrix to avoid silent "
            "densification during long-form extraction"
        )
    if ensembl_id_column not in marker_adata.var.columns:
        raise KeyError(
            f"Identifier column '{ensembl_id_column}' missing from marker_adata.var"
        )
    if cleaned_symbol_column not in marker_adata.var.columns:
        raise KeyError(
            f"Symbol column '{cleaned_symbol_column}' missing from marker_adata.var"
        )

    # Use COO coordinate format directly so the matrix is never densified.
    # Filter explicit stored zeros (data != 0) to preserve the nonzero-only contract.
    coo = marker_adata.X.tocoo()
    nonzero_mask = coo.data != 0
    rows = coo.row[nonzero_mask]
    cols = coo.col[nonzero_mask]
    values = coo.data[nonzero_mask]

    if np.isnan(values).any():
        raise ValueError("marker_adata.X contains NaN expression values")

    # Gather spot/gene identifier arrays once, then index them by COO row/col vectors.
    spot_ids = np.asarray(
        _extract_observation_ids(marker_adata, observation_id_column),
        dtype=object,
    )
    ensembl_ids = marker_adata.var[ensembl_id_column].astype(str).to_numpy(dtype=object)
    gene_symbols = marker_adata.var[cleaned_symbol_column].astype("string").to_numpy(
        dtype=object
    )
    var_names = np.asarray([str(value) for value in marker_adata.var_names], dtype=object)

    return pd.DataFrame(
        {
            observation_id_column: pd.Series(spot_ids[rows], dtype="string"),
            ensembl_id_column: pd.Series(ensembl_ids[cols], dtype="string"),
            "var_name": pd.Series(var_names[cols], dtype="string"),
            cleaned_symbol_column: pd.Series(gene_symbols[cols], dtype="string"),
            "expression": values.astype(np.float64, copy=False),
            "expression_source": pd.Series(
                [expression_source] * len(values),
                dtype="string",
            ),
        }
    )


def build_marker_audit_table(
    annotated_adata: AnnData,
    general_marker_genes: MarkerDictionary = CELLTYPE_MARKER_GENES,
    specific_marker_genes: MarkerDictionary = SPECIFIC_CELLTYPE_MARKER_GENES,
    *,
    include_general: bool = True,
    include_specific: bool = True,
    ensembl_id_column: str = "ensembl_id",
    cleaned_symbol_column: str = "gene_symbol",
) -> pd.DataFrame:
    """Account for every requested ``(panel_type, group_name, marker)`` entry.

    Matches against the cleaned ``gene_symbol`` column so duplicated symbols
    are explicitly flagged as ``matched_ambiguous`` rather than silently
    resolving to only the first feature row.
    """
    _validate_adata_alignment(annotated_adata)
    if ensembl_id_column not in annotated_adata.var.columns:
        raise KeyError(
            f"Identifier column '{ensembl_id_column}' missing from annotated_adata.var"
        )
    if cleaned_symbol_column not in annotated_adata.var.columns:
        raise KeyError(
            f"Symbol column '{cleaned_symbol_column}' missing from annotated_adata.var"
        )

    # Build a reverse index from cleaned gene_symbol -> all matching (ensembl_id, var_name)
    # pairs so duplicated symbols are explicitly audited instead of silently taking row 0.
    matches_by_symbol: dict[str, list[tuple[str, str]]] = {}
    for var_name, ensembl_id, symbol in zip(
        annotated_adata.var_names,
        annotated_adata.var[ensembl_id_column],
        annotated_adata.var[cleaned_symbol_column],
    ):
        if pd.isna(symbol):
            continue
        symbol_str = str(symbol)
        matches_by_symbol.setdefault(symbol_str, []).append(
            (str(ensembl_id), str(var_name))
        )

    records: list[dict[str, Any]] = []
    panels: list[tuple[str, MarkerDictionary]] = []
    if include_general:
        panels.append(("general", general_marker_genes))
    if include_specific:
        panels.append(("specific", specific_marker_genes))

    # Walk every requested (panel_type, group_name, marker) entry without deduplicating
    # across groups, preserving many-to-many lineage membership for downstream scoring.
    for panel_type, panel in panels:
        for group_name, markers in panel.items():
            for marker in markers:
                hits = matches_by_symbol.get(marker, [])
                if not hits:
                    status = "unmatched"
                elif len(hits) == 1:
                    status = "matched"
                else:
                    status = "matched_ambiguous"

                records.append(
                    {
                        "panel_type": panel_type,
                        "group_name": group_name,
                        "requested_marker": marker,
                        "match_status": status,
                        "n_matched_features": len(hits),
                        "matched_ensembl_ids": ";".join(hit[0] for hit in hits)
                        if hits
                        else pd.NA,
                        "matched_var_names": ";".join(hit[1] for hit in hits)
                        if hits
                        else pd.NA,
                    }
                )

    audit_df = pd.DataFrame(records)
    for col in (
        "panel_type",
        "group_name",
        "requested_marker",
        "match_status",
        "matched_ensembl_ids",
        "matched_var_names",
    ):
        audit_df[col] = audit_df[col].astype("string")
    return audit_df


def write_silver_tables(
    annotated_adata: AnnData,
    marker_adata: AnnData,
    output_dir: str | Path,
    *,
    general_marker_genes: MarkerDictionary = CELLTYPE_MARKER_GENES,
    specific_marker_genes: MarkerDictionary = SPECIFIC_CELLTYPE_MARKER_GENES,
    include_general: bool = True,
    include_specific: bool = True,
    observation_id_column: str = "spot_id",
    ensembl_id_column: str = "ensembl_id",
    cleaned_symbol_column: str = "gene_symbol",
    final_label_column: str = "var_name_base",
    spatial_key: str = "spatial",
    expression_source: str = "X",
    units_status: str = "unspecified_source_units",
    compression: str = "snappy",
    filenames: Mapping[str, str] | None = None,
    audit_report_filename: str = "extraction_audit.json",
    run_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Write all five Silver Parquet tables and an extraction audit JSON."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    names = dict(DEFAULT_SILVER_FILENAMES)
    if filenames is not None:
        names.update(filenames)

    obs_df = build_obs_table(
        annotated_adata,
        observation_id_column=observation_id_column,
    )
    var_df = build_var_table(
        annotated_adata,
        ensembl_id_column=ensembl_id_column,
        cleaned_symbol_column=cleaned_symbol_column,
        final_label_column=final_label_column,
    )
    spatial_df = build_spatial_coordinates_table(
        annotated_adata,
        spatial_key=spatial_key,
        observation_id_column=observation_id_column,
        units_status=units_status,
    )
    expr_df = build_marker_expression_long_table(
        marker_adata,
        observation_id_column=observation_id_column,
        ensembl_id_column=ensembl_id_column,
        cleaned_symbol_column=cleaned_symbol_column,
        expression_source=expression_source,
    )
    marker_audit_df = build_marker_audit_table(
        annotated_adata,
        general_marker_genes=general_marker_genes,
        specific_marker_genes=specific_marker_genes,
        include_general=include_general,
        include_specific=include_specific,
        ensembl_id_column=ensembl_id_column,
        cleaned_symbol_column=cleaned_symbol_column,
    )

    # Persist all five normalized Silver tables using Snappy compression.
    tables = {
        "observations": obs_df,
        "variables": var_df,
        "spatial_coordinates": spatial_df,
        "marker_expression": expr_df,
        "marker_audit": marker_audit_df,
    }
    written_paths: dict[str, Path] = {}
    for key, df in tables.items():
        target = out_path / names[key]
        df.to_parquet(target, index=False, compression=compression)
        written_paths[key] = target

    # Emit a compact, machine-readable audit sidecar for traceability and run diffing.
    audit_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dimensions": {
            "n_obs": int(annotated_adata.n_obs),
            "n_vars": int(annotated_adata.n_vars),
            "n_marker_vars": int(marker_adata.n_vars),
            "n_nonzero_marker_entries": int(len(expr_df)),
        },
        "table_row_counts": {key: int(len(df)) for key, df in tables.items()},
        "marker_audit_status_counts": (
            marker_audit_df["match_status"].value_counts().to_dict()
        ),
        "var_symbol_status_counts": (
            var_df["symbol_status"].value_counts().to_dict()
        ),
        "compression": compression,
        "expression_source": expression_source,
        "units_status": units_status,
        "run_metadata": dict(run_metadata) if run_metadata else {},
    }
    audit_path = out_path / audit_report_filename
    audit_path.write_text(
        json.dumps(audit_payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    written_paths["extraction_audit"] = audit_path
    return written_paths


def _validate_adata_alignment(adata: AnnData) -> None:
    if not isinstance(adata, AnnData):
        raise TypeError(f"Expected an AnnData object, got {type(adata).__name__}")
    if adata.n_obs != len(adata.obs):
        raise ValueError("AnnData observation alignment invalid: n_obs != len(obs)")
    if adata.n_vars != len(adata.var) or adata.n_vars != len(adata.var_names):
        raise ValueError(
            "AnnData feature alignment invalid: n_vars, len(var), and len(var_names) must agree"
        )
    if adata.X is not None and adata.X.shape != adata.shape:
        raise ValueError("AnnData matrix alignment invalid: X.shape != (n_obs, n_vars)")


def _extract_observation_ids(
    adata: AnnData,
    observation_id_column: str,
) -> list[str]:
    if observation_id_column in adata.obs.columns:
        return [str(value) for value in adata.obs[observation_id_column]]
    return [str(value) for value in adata.obs_names]
