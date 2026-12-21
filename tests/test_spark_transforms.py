"""Tests for Visium in_tissue Gold gating, PySpark summary parity, and import isolation."""

from __future__ import annotations

import builtins
from pathlib import Path
import sys
import types

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse

from src.extract.gene_annotations import annotate_gene_names
from src.extract.marker_matrix import extract_marker_matrix
from src.extract.silver_writer import write_silver_tables
from src.transform.gold_duckdb import build_gold_tables_duckdb
import src.transform.spark_transforms as spark_module
from src.transform.spark_transforms import (
    assert_marker_summary_parity,
    build_marker_summary_spark,
    check_java_available,
    compare_marker_summaries,
)


GENERAL_PANEL = {
    "Hepatocyte": ("ALB",),
    "Endothelial": ("PECAM1",),
    "B cell": ("CD79A",),
}
SPECIFIC_PANEL = {
    "P-Hepato": ("ALB",),
}


@pytest.fixture
def in_tissue_silver_dir(tmp_path: Path) -> Path:
    """Build Silver inputs containing both in_tissue=1 spots and an off-tissue ambient spot.

    Sample S1 has 3 total grid spots:
    - S1:T1 (in_tissue=1): ALB = 6.0, PECAM1_A = 1.0, PECAM1_B = 2.0
    - S1:T2 (in_tissue=1): all zeros (implicit zero tissue spot)
    - S1:GLASS (in_tissue=0): ALB = 99.0 (off-tissue ambient noise; must be excluded!)
    """
    spot_ids = ["S1:T1", "S1:T2", "S1:GLASS"]
    obs = pd.DataFrame(
        {
            "spot_id": spot_ids,
            "sample_id": ["S1", "S1", "S1"],
            "raw_barcode": ["T1", "T2", "GLASS"],
            "in_tissue": [1, 1, 0],
        },
        index=spot_ids,
    )
    var = pd.DataFrame(
        {"feature_name": ["ALB", "PECAM1", "PECAM1"]},
        index=["ENSG_ALB", "ENSG_PECAM1_A", "ENSG_PECAM1_B"],
    )
    values = np.array(
        [
            [6.0, 1.0, 2.0],   # S1:T1 (in tissue)
            [0.0, 0.0, 0.0],   # S1:T2 (in tissue, zero-only)
            [99.0, 0.0, 0.0],  # S1:GLASS (off tissue; must not enter Gold)
        ],
        dtype=np.float64,
    )
    adata = AnnData(X=sparse.csr_matrix(values), obs=obs, var=var)
    adata.obsm["spatial"] = np.array([[10.0, 10.0], [20.0, 20.0], [90.0, 90.0]])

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


def test_in_tissue_gate_excludes_off_tissue_spots_and_ambient_counts(
    in_tissue_silver_dir: Path,
    tmp_path: Path,
) -> None:
    pytest.importorskip("duckdb")
    gold_dir = tmp_path / "gold"
    outputs = build_gold_tables_duckdb(
        in_tissue_silver_dir,
        gold_dir,
        filter_in_tissue=True,
    )

    # Silver obs retains all 3 grid spots, while Gold restricts to the 2 tissue spots.
    metrics = pd.read_parquet(outputs["pipeline_metrics"]).iloc[0]
    assert metrics["n_obs"] == 3
    assert metrics["n_eligible_spots"] == 2
    assert bool(metrics["in_tissue_filter_applied"]) is True

    summary = pd.read_parquet(outputs["marker_expression_summary"])
    alb = summary.query("requested_marker == 'ALB'").iloc[0]
    # Only S1:T1 (6.0) of 2 eligible tissue spots is positive -> 50.0%, mean_all = 3.0.
    assert alb["n_eligible_spots"] == 2
    assert alb["n_positive_spots"] == 1
    assert alb["detection_rate_pct"] == pytest.approx(50.0)
    assert alb["mean_expression_all_spots"] == pytest.approx(3.0)
    assert alb["mean_expression_positive_spots"] == pytest.approx(6.0)

    scores = pd.read_parquet(outputs["compartment_scores"])
    assert "S1:GLASS" not in set(scores["spot_id"])


def test_compare_marker_summaries_accepts_within_tolerance_and_rejects_null_drift(
    in_tissue_silver_dir: Path,
    tmp_path: Path,
) -> None:
    pytest.importorskip("duckdb")
    gold_dir = tmp_path / "gold"
    outputs = build_gold_tables_duckdb(in_tissue_silver_dir, gold_dir)
    duck_path = outputs["marker_expression_summary"]

    # Simulate a Spark output with tiny 5e-8 floating-point noise on measured rows.
    jittered = pd.read_parquet(duck_path)
    measured_mask = jittered["availability_status"] != "unavailable"
    jittered.loc[measured_mask, "mean_expression_all_spots"] += 5e-8
    spark_ok_path = tmp_path / "spark_ok.parquet"
    jittered.to_parquet(spark_ok_path, index=False)

    report = assert_marker_summary_parity(duck_path, spark_ok_path, atol=1e-6)
    assert report.passed is True
    assert report.n_rows_compared == 3
    assert report.max_abs_diff == pytest.approx(5e-8, abs=1e-12)

    # Corrupting an unavailable NULL rate to 0.0 must fail parity immediately.
    bad_null = pd.read_parquet(duck_path)
    bad_null.loc[bad_null["requested_marker"] == "CD79A", "detection_rate_pct"] = 0.0
    spark_bad_path = tmp_path / "spark_bad.parquet"
    bad_null.to_parquet(spark_bad_path, index=False)

    failed = compare_marker_summaries(duck_path, spark_bad_path, atol=1e-6)
    assert failed.passed is False
    assert any("detection_rate_pct_null_mask_mismatch" in m for m in failed.mismatches)


def test_spark_module_import_performs_no_jvm_or_pyspark_startup(monkeypatch) -> None:
    module_path = Path(spark_module.__file__)
    source = module_path.read_text(encoding="utf-8")
    code = compile(source, str(module_path), "exec")

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith("pyspark"):
            raise AssertionError("pyspark must be imported lazily, not at import time")
        return real_import(name, *args, **kwargs)

    isolated = types.ModuleType("isolated_spark_transforms")
    isolated.__file__ = str(module_path)

    with monkeypatch.context() as ctx:
        ctx.setattr(builtins, "__import__", guarded_import)
        ctx.setitem(sys.modules, "isolated_spark_transforms", isolated)
        exec(code, isolated.__dict__)


def test_end_to_end_duckdb_vs_pyspark_parity_when_java_available(
    in_tissue_silver_dir: Path,
    tmp_path: Path,
) -> None:
    pytest.importorskip("duckdb")
    pytest.importorskip("pyspark")
    java_ok, java_info = check_java_available()
    if not java_ok:
        pytest.skip(f"Skipping live JVM PySpark test: {java_info}")

    gold_dir = tmp_path / "gold"
    duck_outputs = build_gold_tables_duckdb(
        in_tissue_silver_dir,
        gold_dir,
        expression_scale_status="synthetic_scale",
        filter_in_tissue=True,
    )
    spark_out = build_marker_summary_spark(
        in_tissue_silver_dir,
        gold_dir / "marker_expression_summary_spark.parquet",
        expression_scale_status="synthetic_scale",
        filter_in_tissue=True,
    )

    report = assert_marker_summary_parity(
        duck_outputs["marker_expression_summary"],
        spark_out,
        atol=1e-6,
    )
    assert report.passed is True
