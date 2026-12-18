"""Unit tests for Gold-layer DuckDB analytical summaries and scoring gates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from src.extract.gene_annotations import annotate_gene_names
from src.extract.marker_matrix import extract_marker_matrix
from src.extract.silver_writer import write_silver_tables
from src.transform.gold_duckdb import build_gold_tables_duckdb


GENERAL_PANEL = {
    "Hepatocyte": ("ALB",),
    "Endothelial": ("PECAM1",),
    "B cell": ("CD79A",),
    "Mixed": ("ALB", "CD79A"),
}
SPECIFIC_PANEL = {
    "P-Hepato": ("ALB",),
}


@pytest.fixture
def gold_fixture_silver_dir(tmp_path: Path) -> Path:
    """Create Silver Parquet inputs where sample S1 has 5 spots (2 ALB-positive = 40%)."""
    sample_ids = ["S1"] * 5 + ["S2"] * 2
    raw_barcodes = ["B1", "B2", "B3", "B4", "B5", "B1", "Z0"]
    spot_ids = [f"{s}:{b}" for s, b in zip(sample_ids, raw_barcodes)]

    obs = pd.DataFrame(
        {"spot_id": spot_ids, "sample_id": sample_ids, "raw_barcode": raw_barcodes},
        index=spot_ids,
    )
    var = pd.DataFrame(
        {"feature_name": ["ALB", "PECAM1", "PECAM1", "OTHER"]},
        index=["ENSG_ALB", "ENSG_PECAM1_A", "ENSG_PECAM1_B", "ENSG_OTHER"],
    )
    # Cols: ALB, PECAM1_A, PECAM1_B, OTHER
    # S1: 5 spots -> ALB positive in B1 (10) and B3 (5) => 2/5 = 40.0%
    # S1:B2 has BOTH PECAM1_A (2) and PECAM1_B (3) => must count as 1 positive spot
    # S2:Z0 is a zero-only spot
    values = np.array(
        [
            [10.0, 0.0, 0.0, 1.0],  # S1:B1
            [0.0, 2.0, 3.0, 0.0],   # S1:B2 (ambiguous PECAM1 in both features)
            [5.0, 0.0, 0.0, 0.0],   # S1:B3
            [0.0, 0.0, 0.0, 0.0],   # S1:B4
            [0.0, 0.0, 0.0, 0.0],   # S1:B5
            [0.0, 1.0, 0.0, 2.0],   # S2:B1
            [0.0, 0.0, 0.0, 0.0],   # S2:Z0 (all zeros)
        ],
        dtype=np.float64,
    )
    adata = AnnData(X=sparse.csr_matrix(values), obs=obs, var=var)
    adata.obsm["spatial"] = np.array([[i * 10.0, i * 20.0] for i in range(7)])

    annotated, _ = annotate_gene_names(adata, copy=True)
    marker_adata, _ = extract_marker_matrix(
        annotated,
        general_marker_genes=GENERAL_PANEL,
        specific_marker_genes=SPECIFIC_PANEL,
        copy=True,
    )
    silver_dir = tmp_path / "silver"
    write_silver_tables(
        annotated,
        marker_adata,
        silver_dir,
        general_marker_genes=GENERAL_PANEL,
        specific_marker_genes=SPECIFIC_PANEL,
    )
    return silver_dir


def test_detection_rate_uses_all_eligible_spots_and_flags_unavailable(
    gold_fixture_silver_dir: Path,
    tmp_path: Path,
) -> None:
    pytest.importorskip("duckdb")
    gold_dir = tmp_path / "gold"
    outputs = build_gold_tables_duckdb(
        gold_fixture_silver_dir,
        gold_dir,
        run_id="test-run-1",
        min_coverage_threshold=0.5,
    )

    summary = pd.read_parquet(outputs["marker_expression_summary"])
    s1_alb = summary.query("sample_id == 'S1' and requested_marker == 'ALB'").iloc[0]
    assert s1_alb["availability_status"] == "measured"
    assert s1_alb["n_eligible_spots"] == 5
    assert s1_alb["n_positive_spots"] == 2
    assert s1_alb["detection_rate_pct"] == pytest.approx(40.0)
    assert s1_alb["mean_expression_all_spots"] == pytest.approx(3.0)
    assert s1_alb["mean_expression_positive_spots"] == pytest.approx(7.5)

    # Absent marker CD79A must be unavailable with NULL rates, never 0%.
    s1_cd79a = summary.query("sample_id == 'S1' and requested_marker == 'CD79A'").iloc[0]
    assert s1_cd79a["availability_status"] == "unavailable"
    assert pd.isna(s1_cd79a["n_positive_spots"])
    assert pd.isna(s1_cd79a["detection_rate_pct"])
    assert pd.isna(s1_cd79a["mean_expression_all_spots"])

    # Ambiguous marker PECAM1 in S1:B2 (two features) counts as 1 positive spot of 5 = 20%.
    s1_pecam = summary.query("sample_id == 'S1' and requested_marker == 'PECAM1'").iloc[0]
    assert s1_pecam["availability_status"] == "measured_ambiguous"
    assert s1_pecam["n_positive_spots"] == 1
    assert s1_pecam["detection_rate_pct"] == pytest.approx(20.0)


def test_compartment_scores_respect_coverage_threshold_and_zero_only_spots(
    gold_fixture_silver_dir: Path,
    tmp_path: Path,
) -> None:
    pytest.importorskip("duckdb")
    gold_dir = tmp_path / "gold"
    outputs = build_gold_tables_duckdb(
        gold_fixture_silver_dir,
        gold_dir,
        run_id="test-run-2",
        min_coverage_threshold=0.75,
        include_ambiguous_in_scores=False,
    )

    scores = pd.read_parquet(outputs["compartment_scores"])
    # Mixed has 1 measured (ALB) of 2 requested = 0.5 < 0.75 -> unscored (NULL).
    mixed_row = scores.query("spot_id == 'S1:B1' and group_name == 'Mixed'").iloc[0]
    assert bool(mixed_row["is_scored"]) is False
    assert pd.isna(mixed_row["compartment_score"])

    # Zero-only spot S2:Z0 stays in the output with 0.0 score for Hepatocyte.
    z0_hep = scores.query("spot_id == 'S2:Z0' and group_name == 'Hepatocyte'").iloc[0]
    assert bool(z0_hep["is_scored"]) is True
    assert z0_hep["compartment_score"] == pytest.approx(0.0)

    # Endothelial has only ambiguous PECAM1; excluded when include_ambiguous_in_scores=False.
    s1_endo = scores.query("spot_id == 'S1:B2' and group_name == 'Endothelial'").iloc[0]
    assert bool(s1_endo["is_scored"]) is False
    assert pd.isna(s1_endo["compartment_score"])


def test_pipeline_run_metrics_and_idempotent_rerun(
    gold_fixture_silver_dir: Path,
    tmp_path: Path,
) -> None:
    pytest.importorskip("duckdb")
    gold_dir = tmp_path / "gold"
    outputs = build_gold_tables_duckdb(gold_fixture_silver_dir, gold_dir)
    metrics_1 = pd.read_parquet(outputs["pipeline_metrics"])
    assert len(metrics_1) == 1
    assert metrics_1.iloc[0]["n_samples"] == 2
    assert metrics_1.iloc[0]["n_obs"] == 7
    assert metrics_1.iloc[0]["n_matched_markers_unique"] == 1
    assert metrics_1.iloc[0]["n_ambiguous_markers_unique"] == 1
    assert metrics_1.iloc[0]["n_unmatched_markers_unique"] == 1

    # Rerun overwrites cleanly without duplicating rows.
    outputs_2 = build_gold_tables_duckdb(gold_fixture_silver_dir, gold_dir)
    metrics_2 = pd.read_parquet(outputs_2["pipeline_metrics"])
    assert metrics_2.iloc[0]["n_summary_rows"] == metrics_1.iloc[0]["n_summary_rows"]
    assert (
        metrics_2.iloc[0]["n_compartment_score_rows"]
        == metrics_1.iloc[0]["n_compartment_score_rows"]
    )
