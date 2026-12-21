"""Tests for Silver Parquet extraction and DuckDB read-back validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from src.extract.gene_annotations import annotate_gene_names
from src.extract.marker_matrix import extract_marker_matrix
from src.extract.silver_writer import (
    build_marker_audit_table,
    build_marker_expression_long_table,
    build_obs_table,
    build_spatial_coordinates_table,
    build_var_table,
    write_silver_tables,
)
from src.validate.silver_checks import assert_silver_valid, validate_silver_tables


GENERAL_PANEL = {
    "Hepatocyte": ("ALB",),
    "Endothelial": ("PECAM1",),
    "B cell": ("CD79A",),
}
SPECIFIC_PANEL = {
    "P-Hepato": ("ALB",),
}


@pytest.fixture
def multisample_fixture() -> AnnData:
    """Create a tiny multi-sample Visium-like fixture with edge cases.

    Edge cases covered:
    - Two samples (S1, S2) with repeated raw barcode BARCODE_A
    - Composite spot_id = '{sample_id}:{raw_barcode}'
    - Sparse zeros plus one zero-only spot (S2:BARCODE_Z)
    - One absent marker (CD79A)
    - One ambiguous symbol (PECAM1 on ENSG_PECAM1_A and ENSG_PECAM1_B)
    - One missing symbol (ENSG_UNMAPPED -> Ensembl fallback)
    - Finite known spatial coordinates
    """
    sample_ids = ["S1", "S1", "S1", "S2", "S2", "S2"]
    raw_barcodes = [
        "BARCODE_A",
        "BARCODE_B",
        "BARCODE_C",
        "BARCODE_A",
        "BARCODE_D",
        "BARCODE_Z",
    ]
    spot_ids = [f"{s}:{b}" for s, b in zip(sample_ids, raw_barcodes)]

    obs = pd.DataFrame(
        {
            "spot_id": spot_ids,
            "sample_id": sample_ids,
            "raw_barcode": raw_barcodes,
        },
        index=spot_ids,
    )
    var = pd.DataFrame(
        {
            "feature_name": ["ALB", "PECAM1", "PECAM1", None, "NONMARKER"],
        },
        index=[
            "ENSG_ALB",
            "ENSG_PECAM1_A",
            "ENSG_PECAM1_B",
            "ENSG_UNMAPPED",
            "ENSG_OTHER",
        ],
    )
    # Rows: S1:A, S1:B, S1:C, S2:A, S2:D, S2:Z (all zeros)
    # Cols: ALB, PECAM1_A, PECAM1_B, UNMAPPED, OTHER
    matrix = np.array(
        [
            [5.0, 2.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 3.0, 1.0, 0.0],
            [4.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 2.0],
            [2.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    adata = AnnData(X=sparse.csr_matrix(matrix), obs=obs, var=var)
    adata.obsm["spatial"] = np.array(
        [
            [10.0, 20.0],
            [11.0, 21.0],
            [12.0, 22.0],
            [50.0, 60.0],
            [51.0, 61.0],
            [52.0, 62.0],
        ],
        dtype=np.float64,
    )
    return adata


def test_var_table_flags_mapped_ambiguous_and_missing_fallback(
    multisample_fixture: AnnData,
) -> None:
    annotated, _ = annotate_gene_names(multisample_fixture, copy=True)

    var_df = build_var_table(annotated)
    status_by_id = dict(zip(var_df["ensembl_id"], var_df["symbol_status"]))

    assert status_by_id["ENSG_ALB"] == "mapped"
    assert status_by_id["ENSG_PECAM1_A"] == "ambiguous"
    assert status_by_id["ENSG_PECAM1_B"] == "ambiguous"
    assert status_by_id["ENSG_UNMAPPED"] == "missing_fallback"
    assert status_by_id["ENSG_OTHER"] == "mapped"


def test_marker_audit_preserves_panel_membership_and_ambiguity(
    multisample_fixture: AnnData,
) -> None:
    annotated, _ = annotate_gene_names(multisample_fixture, copy=True)

    audit_df = build_marker_audit_table(
        annotated,
        general_marker_genes=GENERAL_PANEL,
        specific_marker_genes=SPECIFIC_PANEL,
    )

    assert len(audit_df) == 4
    status_lookup = {
        (row.panel_type, row.group_name, row.requested_marker): row.match_status
        for row in audit_df.itertuples(index=False)
    }
    assert status_lookup[("general", "Hepatocyte", "ALB")] == "matched"
    assert status_lookup[("specific", "P-Hepato", "ALB")] == "matched"
    assert status_lookup[("general", "Endothelial", "PECAM1")] == "matched_ambiguous"
    assert status_lookup[("general", "B cell", "CD79A")] == "unmatched"

    pecam_row = audit_df.loc[audit_df["requested_marker"] == "PECAM1"].iloc[0]
    assert pecam_row["n_matched_features"] == 2
    assert pecam_row["matched_ensembl_ids"] == "ENSG_PECAM1_A;ENSG_PECAM1_B"


def test_marker_expression_long_excludes_zeros_and_keeps_sparse(
    multisample_fixture: AnnData,
) -> None:
    annotated, _ = annotate_gene_names(multisample_fixture, copy=True)
    marker_adata, _ = extract_marker_matrix(
        annotated,
        general_marker_genes=GENERAL_PANEL,
        specific_marker_genes=SPECIFIC_PANEL,
        copy=True,
    )

    expr_df = build_marker_expression_long_table(marker_adata)

    expected_nnz = int((marker_adata.X != 0).sum())
    assert len(expr_df) == expected_nnz
    assert (expr_df["expression"] != 0).all()
    assert "S2:BARCODE_Z" not in set(expr_df["spot_id"])
    assert "S1:BARCODE_A" in set(expr_df["spot_id"])
    assert "S2:BARCODE_A" in set(expr_df["spot_id"])


def test_write_and_validate_silver_tables_with_duckdb(
    multisample_fixture: AnnData,
    tmp_path: Path,
) -> None:
    pytest.importorskip("duckdb")
    annotated, _ = annotate_gene_names(multisample_fixture, copy=True)
    marker_adata, _ = extract_marker_matrix(
        annotated,
        general_marker_genes=GENERAL_PANEL,
        specific_marker_genes=SPECIFIC_PANEL,
        copy=True,
    )

    silver_dir = tmp_path / "silver"
    paths = write_silver_tables(
        annotated,
        marker_adata,
        silver_dir,
        general_marker_genes=GENERAL_PANEL,
        specific_marker_genes=SPECIFIC_PANEL,
        run_metadata={"mode": "fixture"},
    )

    expected_nnz = int((marker_adata.X != 0).sum())
    report = assert_silver_valid(
        silver_dir,
        expected_n_obs=6,
        expected_n_vars=5,
        expected_n_nonzero=expected_nnz,
    )
    assert report.passed

    audit_payload = json.loads(paths["extraction_audit"].read_text(encoding="utf-8"))
    assert audit_payload["dimensions"]["n_obs"] == 6
    assert audit_payload["dimensions"]["n_nonzero_marker_entries"] == expected_nnz

    # Rerun produces identical logical row counts without appending duplicates.
    write_silver_tables(
        annotated,
        marker_adata,
        silver_dir,
        general_marker_genes=GENERAL_PANEL,
        specific_marker_genes=SPECIFIC_PANEL,
        run_metadata={"mode": "fixture"},
    )
    rerun_report = validate_silver_tables(
        silver_dir,
        expected_n_obs=6,
        expected_n_vars=5,
        expected_n_nonzero=expected_nnz,
    )
    assert rerun_report.passed


def test_spatial_coordinates_reject_non_finite_values(
    multisample_fixture: AnnData,
) -> None:
    broken = multisample_fixture.copy()
    broken.obsm["spatial"][0, 0] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        build_spatial_coordinates_table(broken)


def test_build_obs_table_rejects_duplicate_obs_names_without_composite_key() -> None:
    # Simulate two Visium sections sharing raw 10x barcode 'AAACAAGT-1' without spot_id.
    obs = pd.DataFrame(
        {"sample_id": ["S1", "S2"]},
        index=["AAACAAGT-1", "AAACAAGT-1"],
    )
    var = pd.DataFrame({"feature_name": ["ALB"]}, index=["ENSG_ALB"])
    with pytest.warns(UserWarning, match="Observation names are not unique"):
        adata = AnnData(X=sparse.csr_matrix([[1.0], [2.0]]), obs=obs, var=var)

    with pytest.raises(ValueError, match="adata.obs_names must be unique"):
        build_obs_table(adata)
