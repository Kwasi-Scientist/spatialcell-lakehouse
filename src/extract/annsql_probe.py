"""Bounded-memory AnnSQL metadata cross-check with explicit DuckDB fallback.

``AnnSQL(adata=...)`` internally densifies ``adata.X`` and mutates ``adata.var``
in place. To respect SpatialCell Lakehouse bioinformatics invariants, this
module:
1. Enforces an explicit ``max_dense_bytes`` memory budget before invoking
   ``AnnSQL`` (intended for marker-sliced ``AnnData``, never uncontrolled
   full-transcriptome densification).
2. Operates on a defensive ``.copy()`` so the caller's ``AnnData`` is untouched.
3. Reconciles SQL-queried row counts, ``spot_id`` keys, ``ensembl_id`` keys,
   and per-sample spot counts against the source ``AnnData``.
4. Records an explicit, non-silent ``duckdb_fallback`` (with ``fallback_reason``)
   whenever ``AnnSQL`` is absent, incompatible, or exceeds the dense budget.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import io
from typing import Any

import pandas as pd
from anndata import AnnData


DEFAULT_MAX_DENSE_BYTES = 64 * 1024 * 1024  # 64 MiB dense budget (4992 x 259 x 8 is ~10.3 MiB)


@dataclass(frozen=True)
class AnnSQLCrossCheckReport:
    """Structured outcome of reconciling AnnSQL metadata queries with AnnData."""

    passed: bool
    backend_used: str
    fallback_used: bool
    fallback_reason: str | None
    estimated_dense_bytes: int
    anndata_n_obs: int
    sql_n_obs: int
    anndata_n_marker_vars: int
    sql_n_marker_vars: int
    obs_keys_match_exact: bool
    var_ensembl_keys_match_exact: bool
    sample_counts_match_exact: bool
    sample_spot_counts: dict[str, int]
    mismatches: tuple[str, ...]


def estimate_dense_matrix_bytes(
    n_obs: int,
    n_vars: int,
    *,
    itemsize: int = 8,
) -> int:
    """Return conservative dense allocation estimate in bytes (default float64)."""
    if n_obs < 0 or n_vars < 0 or itemsize <= 0:
        raise ValueError("n_obs and n_vars must be >= 0 and itemsize must be > 0")
    return int(n_obs) * int(n_vars) * int(itemsize)


def run_annsql_metadata_crosscheck(
    marker_adata: AnnData,
    *,
    observation_id_column: str = "spot_id",
    ensembl_id_column: str = "ensembl_id",
    sample_id_column: str = "sample_id",
    max_dense_bytes: int = DEFAULT_MAX_DENSE_BYTES,
    allow_fallback: bool = True,
    annsql_cls: Any | None = None,
) -> AnnSQLCrossCheckReport:
    """Query metadata via AnnSQL and compare keys and counts against ``marker_adata``.

    Never mutates ``marker_adata``. When ``allow_fallback=True``, falls back
    explicitly to an in-memory DuckDB query over ``obs`` and ``var`` DataFrames
    (without densifying ``X``) if ``AnnSQL`` is unavailable, raises an error,
    or exceeds ``max_dense_bytes``.
    """
    if not isinstance(marker_adata, AnnData):
        raise TypeError(f"Expected AnnData, got {type(marker_adata).__name__}")
    if max_dense_bytes <= 0:
        raise ValueError("max_dense_bytes must be a positive integer")
    if ensembl_id_column not in marker_adata.var.columns:
        raise KeyError(
            f"Required identifier column '{ensembl_id_column}' missing from marker_adata.var"
        )
    if sample_id_column not in marker_adata.obs.columns:
        raise KeyError(
            f"Required sample column '{sample_id_column}' missing from marker_adata.obs"
        )

    # Compute expected ground truth directly from AnnData before running SQL.
    expected_spot_ids = (
        [str(v) for v in marker_adata.obs[observation_id_column]]
        if observation_id_column in marker_adata.obs.columns
        else [str(v) for v in marker_adata.obs_names]
    )
    expected_ensembl_ids = [str(v) for v in marker_adata.var[ensembl_id_column]]
    expected_sample_counts = {
        str(k): int(v)
        for k, v in (
            marker_adata.obs[sample_id_column]
            .astype(str)
            .value_counts()
            .sort_index()
            .items()
        )
    }

    estimated_bytes = estimate_dense_matrix_bytes(
        marker_adata.n_obs,
        marker_adata.n_vars,
    )

    backend_used = "annsql"
    fallback_used = False
    fallback_reason: str | None = None
    sql_obs_df: pd.DataFrame | None = None
    sql_var_df: pd.DataFrame | None = None
    sql_sample_df: pd.DataFrame | None = None

    obs_col_q = _quote_ident(observation_id_column)
    ens_col_q = _quote_ident(ensembl_id_column)
    smp_col_q = _quote_ident(sample_id_column)

    obs_query = f"SELECT CAST({obs_col_q} AS VARCHAR) AS spot_id FROM obs"
    var_query = f"SELECT CAST({ens_col_q} AS VARCHAR) AS ensembl_id FROM var"
    sample_query = (
        f"SELECT CAST({smp_col_q} AS VARCHAR) AS sample_id, COUNT(*) AS n_spots "
        f"FROM obs GROUP BY 1 ORDER BY 1"
    )

    # Guard 1: Enforce memory budget before letting AnnSQL call .toarray() on X.
    if estimated_bytes > max_dense_bytes:
        reason = (
            f"estimated_dense_bytes_exceeds_budget:{estimated_bytes}>{max_dense_bytes}"
        )
        if not allow_fallback:
            raise MemoryError(
                f"Refusing to pass matrix to AnnSQL ({reason}); slice to marker "
                "panel first or increase max_dense_bytes explicitly."
            )
        fallback_used = True
        fallback_reason = reason
    else:
        # Guard 2: Resolve AnnSQL lazily and execute on a defensive copy.
        resolved_cls = annsql_cls
        if resolved_cls is None:
            try:
                from AnnSQL import AnnSQL as resolved_cls  # type: ignore[no-redef]
            except Exception as exc:
                if not allow_fallback:
                    raise
                fallback_used = True
                fallback_reason = f"annsql_import_unavailable:{type(exc).__name__}:{exc}"

        if not fallback_used and resolved_cls is not None:
            try:
                # Copy prevents AnnSQL from mutating caller's marker_adata.var in place.
                probe_adata = marker_adata.copy()
                if observation_id_column not in probe_adata.obs.columns:
                    probe_adata.obs.insert(0, observation_id_column, expected_spot_ids)

                # Capture AnnSQL's stdout prints so library logs stay clean.
                with contextlib.redirect_stdout(io.StringIO()):
                    asql = resolved_cls(adata=probe_adata)
                    sql_obs_df = asql.query(obs_query)
                    sql_var_df = asql.query(var_query)
                    sql_sample_df = asql.query(sample_query)
            except Exception as exc:
                if not allow_fallback:
                    raise
                fallback_used = True
                fallback_reason = f"annsql_runtime_error:{type(exc).__name__}:{exc}"

    # Explicit DuckDB metadata fallback when AnnSQL is skipped or unavailable.
    if fallback_used:
        import duckdb

        backend_used = "duckdb_fallback"
        obs_frame = marker_adata.obs.copy(deep=True)
        if observation_id_column not in obs_frame.columns:
            obs_frame.insert(0, observation_id_column, expected_spot_ids)
        var_frame = marker_adata.var.copy(deep=True)

        con = duckdb.connect(database=":memory:")
        try:
            con.register("obs", obs_frame)
            con.register("var", var_frame)
            sql_obs_df = con.execute(obs_query).df()
            sql_var_df = con.execute(var_query).df()
            sql_sample_df = con.execute(sample_query).df()
        finally:
            con.close()

    assert sql_obs_df is not None
    assert sql_var_df is not None
    assert sql_sample_df is not None

    # Reconcile SQL results against AnnData ground truth.
    sql_spot_ids = [str(v) for v in sql_obs_df["spot_id"].tolist()]
    sql_ensembl_ids = [str(v) for v in sql_var_df["ensembl_id"].tolist()]
    sql_sample_counts = {
        str(row.sample_id): int(row.n_spots)
        for row in sql_sample_df.itertuples(index=False)
    }

    mismatches: list[str] = []
    if len(sql_spot_ids) != marker_adata.n_obs:
        mismatches.append(
            f"obs_row_count_mismatch: anndata={marker_adata.n_obs}, sql={len(sql_spot_ids)}"
        )
    obs_keys_match = sql_spot_ids == expected_spot_ids
    if not obs_keys_match:
        mismatches.append("obs_spot_id_sequence_mismatch")

    if len(sql_ensembl_ids) != marker_adata.n_vars:
        mismatches.append(
            f"var_row_count_mismatch: anndata={marker_adata.n_vars}, sql={len(sql_ensembl_ids)}"
        )
    var_keys_match = sql_ensembl_ids == expected_ensembl_ids
    if not var_keys_match:
        mismatches.append("var_ensembl_id_sequence_mismatch")

    sample_counts_match = sql_sample_counts == expected_sample_counts
    if not sample_counts_match:
        mismatches.append(
            f"sample_spot_counts_mismatch: anndata={expected_sample_counts}, sql={sql_sample_counts}"
        )

    return AnnSQLCrossCheckReport(
        passed=len(mismatches) == 0,
        backend_used=backend_used,
        fallback_used=fallback_used,
        fallback_reason=fallback_reason,
        estimated_dense_bytes=estimated_bytes,
        anndata_n_obs=int(marker_adata.n_obs),
        sql_n_obs=len(sql_spot_ids),
        anndata_n_marker_vars=int(marker_adata.n_vars),
        sql_n_marker_vars=len(sql_ensembl_ids),
        obs_keys_match_exact=obs_keys_match,
        var_ensembl_keys_match_exact=var_keys_match,
        sample_counts_match_exact=sample_counts_match,
        sample_spot_counts=sql_sample_counts,
        mismatches=tuple(mismatches),
    )


def assert_annsql_crosscheck_passed(
    marker_adata: AnnData,
    **kwargs: Any,
) -> AnnSQLCrossCheckReport:
    """Run :func:`run_annsql_metadata_crosscheck` and raise ``ValueError`` on mismatch."""
    report = run_annsql_metadata_crosscheck(marker_adata, **kwargs)
    if not report.passed:
        raise ValueError(
            f"AnnSQL metadata cross-check failed ({report.backend_used}): "
            + "; ".join(report.mismatches)
        )
    return report


def _quote_ident(identifier: str) -> str:
    escaped = identifier.replace('"', '""')
    return f'"{escaped}"'
