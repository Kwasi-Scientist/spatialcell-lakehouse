"""Reproduce Gold marker summaries in PySpark and verify keyed parity with DuckDB.

Importing this module performs no JVM check, SparkSession initialization, or
filesystem I/O. PySpark is imported lazily inside session and transform helpers,
and large Silver expression tables are aggregated inside Spark rather than
collected into Pandas.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
import pandas as pd

from src.extract.silver_writer import DEFAULT_SILVER_FILENAMES


KEY_COLUMNS: tuple[str, str] = ("sample_id", "requested_marker")
EXACT_MATCH_COLUMNS: tuple[str, ...] = (
    "match_status",
    "n_matched_features",
    "availability_status",
    "n_eligible_spots",
    "expression_scale_status",
)
FLOAT_PARITY_COLUMNS: tuple[str, ...] = (
    "detection_rate_pct",
    "mean_expression_all_spots",
    "mean_expression_positive_spots",
)


@dataclass(frozen=True)
class ParityReport:
    """Structured comparison report between DuckDB and PySpark Gold summaries."""

    passed: bool
    n_rows_compared: int
    atol: float
    max_abs_diff: float
    mismatches: tuple[str, ...]


def check_java_available(timeout_seconds: float = 10.0) -> tuple[bool, str]:
    """Verify whether a working Java runtime is available for PySpark."""
    # Check JAVA_HOME first when configured, then fall back to system PATH.
    java_home = os.environ.get("JAVA_HOME", "").strip()
    candidates: list[str] = []
    if java_home:
        candidates.append(str(Path(java_home) / "bin" / "java"))
    which_java = shutil.which("java")
    if which_java:
        candidates.append(which_java)

    if not candidates:
        return False, "java_binary_not_found_on_PATH_or_JAVA_HOME"

    java_bin = candidates[0]
    try:
        proc = subprocess.run(
            [java_bin, "-version"],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except Exception as exc:
        return False, f"java_probe_error:{exc}"

    output = (proc.stderr or proc.stdout or "").strip().splitlines()
    first_line = output[0] if output else f"returncode={proc.returncode}"
    if proc.returncode != 0:
        return False, f"java_nonzero_exit:{first_line}"
    return True, first_line


def create_local_spark_session(app_name: str = "SpatialCellLakehouse") -> Any:
    """Create a lightweight local SparkSession tuned for 2-vCPU Colab/dev runs."""
    java_ok, java_info = check_java_available()
    if not java_ok:
        raise RuntimeError(
            f"Cannot start PySpark because no working Java runtime was found ({java_info}). "
            "Install OpenJDK (e.g., Java 17) or run inside Google Colab."
        )

    from pyspark.sql import SparkSession

    # Use 4 shuffle partitions instead of Spark's 200 default to avoid task-scheduling
    # overhead on small/medium marker-panel Parquet inputs in a 2-core container.
    return (
        SparkSession.builder.appName(app_name)
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .getOrCreate()
    )


def build_marker_summary_spark(
    silver_dir: str | Path,
    output_path: str | Path,
    *,
    sample_id_column: str = "sample_id",
    observation_id_column: str = "spot_id",
    expression_scale_status: str = "unknown_source_scale",
    filter_in_tissue: bool = True,
    silver_filenames: Mapping[str, str] | None = None,
    spark: Any | None = None,
) -> Path:
    """Recompute ``marker_expression_summary`` in PySpark from Silver Parquet.

    Preserves the exact Gold biological and data-engineering contract:
    - Restricts eligible spots to ``in_tissue == 1`` when ``filter_in_tissue=True``
      and ``in_tissue`` exists in ``obs.parquet``.
    - Keeps implicit zeros and zero-only tissue spots inside ``n_eligible_spots``.
    - Collapses multi-feature ambiguous gene symbols per ``(spot_id, gene_symbol)``
      so a single spot is never double-counted.
    - Emits ``unavailable`` and ``NULL`` metrics (never ``0%``) for unmatched markers.
    """
    s_dir = Path(silver_dir)
    out_dir = Path(output_path)
    s_names = dict(DEFAULT_SILVER_FILENAMES)
    if silver_filenames is not None:
        s_names.update(silver_filenames)

    required_keys = ("observations", "marker_expression", "marker_audit")
    s_paths = {k: s_dir / s_names[k] for k in required_keys}
    missing = [str(p) for p in s_paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required Silver Parquet input(s) for PySpark summary: "
            + ", ".join(missing)
        )

    owns_session = spark is None
    active_spark = create_local_spark_session() if owns_session else spark

    from pyspark.sql import functions as F
    from pyspark.sql import types as T

    try:
        # 1. Read Silver Parquet tables lazily (no .toPandas() on expression rows).
        obs_df = active_spark.read.parquet(str(s_paths["observations"]))
        expr_df = active_spark.read.parquet(str(s_paths["marker_expression"]))
        audit_df = active_spark.read.parquet(str(s_paths["marker_audit"]))

        # 2. Apply optional Visium in-tissue eligibility gate before any joins.
        if filter_in_tissue and "in_tissue" in obs_df.columns:
            eligible_obs = obs_df.filter(
                F.col("in_tissue").cast(T.IntegerType()) == F.lit(1)
            )
        else:
            eligible_obs = obs_df

        # 3. Per-sample eligible spot denominator (includes implicit zero spots).
        samples_df = eligible_obs.groupBy(
            F.col(sample_id_column).cast(T.StringType()).alias("sample_id")
        ).agg(
            F.countDistinct(F.col(observation_id_column)).alias("n_eligible_spots")
        )

        # 4. Distinct requested markers and match status from marker_audit.parquet.
        requested_df = audit_df.groupBy("requested_marker").agg(
            F.max("match_status").alias("match_status"),
            F.max("n_matched_features").alias("n_matched_features"),
        )

        # 5. Inner-join expression to eligible_obs (dropping off-tissue ambient counts)
        #    and collapse multi-feature ambiguous symbols to one value per (spot, symbol).
        eligible_lookup = eligible_obs.select(
            F.col(observation_id_column).alias("_obs_spot_id"),
            F.col(sample_id_column).cast(T.StringType()).alias("sample_id"),
        )
        spot_marker_df = (
            expr_df.join(
                eligible_lookup,
                expr_df[observation_id_column] == eligible_lookup["_obs_spot_id"],
                how="inner",
            )
            .groupBy(
                "sample_id",
                expr_df[observation_id_column].alias("spot_id"),
                F.col("gene_symbol").alias("requested_marker"),
            )
            .agg(F.sum(F.col("expression").cast(T.DoubleType())).alias("spot_marker_expr"))
        )

        # 6. Aggregate positive spot counts and expression totals per (sample_id, marker).
        agg_df = spot_marker_df.groupBy("sample_id", "requested_marker").agg(
            F.countDistinct(
                F.when(F.col("spot_marker_expr") > 0.0, F.col("spot_id"))
            ).alias("n_positive_spots_raw"),
            F.sum("spot_marker_expr").alias("sum_expression"),
            F.avg(
                F.when(F.col("spot_marker_expr") > 0.0, F.col("spot_marker_expr"))
            ).alias("mean_expression_positive_spots_raw"),
        )

        # 7. Cross-join (samples x requested_markers), left-join positive aggregates,
        #    and enforce the unavailable -> NULL contract identically to DuckDB.
        is_unmatched = F.col("match_status") == F.lit("unmatched")
        pos_coalesced = F.coalesce(F.col("n_positive_spots_raw"), F.lit(0))
        sum_coalesced = F.coalesce(F.col("sum_expression"), F.lit(0.0))

        summary_df = (
            samples_df.crossJoin(requested_df)
            .join(agg_df, on=["sample_id", "requested_marker"], how="left")
            .select(
                F.col("sample_id"),
                F.col("requested_marker"),
                F.col("match_status"),
                F.col("n_matched_features"),
                F.when(is_unmatched, F.lit("unavailable"))
                .when(
                    F.col("match_status") == F.lit("matched_ambiguous"),
                    F.lit("measured_ambiguous"),
                )
                .otherwise(F.lit("measured"))
                .alias("availability_status"),
                F.col("n_eligible_spots"),
                F.when(is_unmatched, F.lit(None).cast(T.LongType()))
                .otherwise(pos_coalesced)
                .alias("n_positive_spots"),
                F.when(is_unmatched, F.lit(None).cast(T.DoubleType()))
                .otherwise(
                    F.round(
                        F.lit(100.0)
                        * pos_coalesced.cast(T.DoubleType())
                        / F.col("n_eligible_spots").cast(T.DoubleType()),
                        4,
                    )
                )
                .alias("detection_rate_pct"),
                F.when(is_unmatched, F.lit(None).cast(T.DoubleType()))
                .otherwise(
                    sum_coalesced / F.col("n_eligible_spots").cast(T.DoubleType())
                )
                .alias("mean_expression_all_spots"),
                F.when(is_unmatched, F.lit(None).cast(T.DoubleType()))
                .otherwise(
                    F.col("mean_expression_positive_spots_raw").cast(T.DoubleType())
                )
                .alias("mean_expression_positive_spots"),
                F.lit(expression_scale_status).alias("expression_scale_status"),
            )
            .orderBy("sample_id", "requested_marker")
        )

        out_dir.parent.mkdir(parents=True, exist_ok=True)
        summary_df.write.mode("overwrite").option("compression", "snappy").parquet(
            str(out_dir)
        )
    finally:
        if owns_session:
            active_spark.stop()

    return out_dir


def compare_marker_summaries(
    duckdb_summary_path: str | Path,
    spark_summary_path: str | Path,
    *,
    atol: float = 1e-6,
) -> ParityReport:
    """Compare DuckDB and PySpark marker summary Parquet outputs by key."""
    if atol < 0:
        raise ValueError(f"atol must be non-negative, got {atol!r}")

    duck_df = pd.read_parquet(duckdb_summary_path)
    spark_df = pd.read_parquet(spark_summary_path)

    mismatches: list[str] = []
    if len(duck_df) != len(spark_df):
        mismatches.append(
            f"row_count_mismatch: duckdb={len(duck_df)}, spark={len(spark_df)}"
        )

    # Check primary-key uniqueness in both outputs before aligning by key.
    if duck_df.duplicated(subset=list(KEY_COLUMNS)).any():
        mismatches.append("duckdb_summary_contains_duplicate_keys")
    if spark_df.duplicated(subset=list(KEY_COLUMNS)).any():
        mismatches.append("spark_summary_contains_duplicate_keys")
    if mismatches:
        return ParityReport(
            passed=False,
            n_rows_compared=min(len(duck_df), len(spark_df)),
            atol=atol,
            max_abs_diff=float("nan"),
            mismatches=tuple(mismatches),
        )

    duck_aligned = duck_df.sort_values(list(KEY_COLUMNS)).reset_index(drop=True)
    spark_aligned = spark_df.sort_values(list(KEY_COLUMNS)).reset_index(drop=True)

    duck_keys = list(
        zip(
            duck_aligned["sample_id"].astype(str),
            duck_aligned["requested_marker"].astype(str),
        )
    )
    spark_keys = list(
        zip(
            spark_aligned["sample_id"].astype(str),
            spark_aligned["requested_marker"].astype(str),
        )
    )
    if duck_keys != spark_keys:
        only_duck = sorted(set(duck_keys) - set(spark_keys))[:5]
        only_spark = sorted(set(spark_keys) - set(duck_keys))[:5]
        mismatches.append(
            f"key_mismatch: only_in_duckdb={only_duck}, only_in_spark={only_spark}"
        )
        return ParityReport(
            passed=False,
            n_rows_compared=len(duck_aligned),
            atol=atol,
            max_abs_diff=float("nan"),
            mismatches=tuple(mismatches),
        )

    # 1. Exact categorical and integer metadata comparison.
    for col in EXACT_MATCH_COLUMNS:
        left = duck_aligned[col].astype("string")
        right = spark_aligned[col].astype("string")
        neq = ~(left.eq(right) | (left.isna() & right.isna()))
        if bool(neq.any()):
            bad_idx = int(np.flatnonzero(neq.to_numpy())[0])
            mismatches.append(
                f"{col}_mismatch_at_{duck_keys[bad_idx]}: "
                f"duckdb={duck_aligned.loc[bad_idx, col]!r}, "
                f"spark={spark_aligned.loc[bad_idx, col]!r}"
            )

    # 2. Exact integer + NULL-mask check on n_positive_spots (unavailable must stay NULL).
    duck_pos_na = duck_aligned["n_positive_spots"].isna()
    spark_pos_na = spark_aligned["n_positive_spots"].isna()
    if not duck_pos_na.equals(spark_pos_na):
        bad_idx = int(np.flatnonzero((duck_pos_na != spark_pos_na).to_numpy())[0])
        mismatches.append(
            f"n_positive_spots_null_mask_mismatch_at_{duck_keys[bad_idx]}: "
            f"duckdb={duck_aligned.loc[bad_idx, 'n_positive_spots']!r}, "
            f"spark={spark_aligned.loc[bad_idx, 'n_positive_spots']!r}"
        )
    else:
        valid_pos = ~duck_pos_na
        if bool(valid_pos.any()):
            left_pos = duck_aligned.loc[valid_pos, "n_positive_spots"].astype(np.int64)
            right_pos = spark_aligned.loc[valid_pos, "n_positive_spots"].astype(np.int64)
            if not (left_pos == right_pos).all():
                rel_bad = int(np.flatnonzero((left_pos != right_pos).to_numpy())[0])
                abs_bad = int(left_pos.index[rel_bad])
                mismatches.append(
                    f"n_positive_spots_value_mismatch_at_{duck_keys[abs_bad]}: "
                    f"duckdb={left_pos.iloc[rel_bad]}, spark={right_pos.iloc[rel_bad]}"
                )

    # 3. Floating-point parity + NULL-mask check on rate and mean columns.
    max_abs_diff = 0.0
    for col in FLOAT_PARITY_COLUMNS:
        left_na = duck_aligned[col].isna()
        right_na = spark_aligned[col].isna()
        if not left_na.equals(right_na):
            bad_idx = int(np.flatnonzero((left_na != right_na).to_numpy())[0])
            mismatches.append(
                f"{col}_null_mask_mismatch_at_{duck_keys[bad_idx]}: "
                f"duckdb={duck_aligned.loc[bad_idx, col]!r}, "
                f"spark={spark_aligned.loc[bad_idx, col]!r}"
            )
            continue

        valid = ~left_na
        if bool(valid.any()):
            diffs = np.abs(
                duck_aligned.loc[valid, col].to_numpy(dtype=np.float64)
                - spark_aligned.loc[valid, col].to_numpy(dtype=np.float64)
            )
            col_max = float(np.max(diffs))
            max_abs_diff = max(max_abs_diff, col_max)
            if col_max > atol:
                rel_bad = int(np.argmax(diffs))
                abs_bad = int(duck_aligned.loc[valid].index[rel_bad])
                mismatches.append(
                    f"{col}_exceeds_atol_at_{duck_keys[abs_bad]}: "
                    f"diff={col_max:.3e} > atol={atol:.3e}"
                )

    return ParityReport(
        passed=len(mismatches) == 0,
        n_rows_compared=len(duck_aligned),
        atol=atol,
        max_abs_diff=max_abs_diff,
        mismatches=tuple(mismatches),
    )


def assert_marker_summary_parity(
    duckdb_summary_path: str | Path,
    spark_summary_path: str | Path,
    *,
    atol: float = 1e-6,
) -> ParityReport:
    """Compare DuckDB and PySpark summaries and raise ``ValueError`` on drift."""
    report = compare_marker_summaries(
        duckdb_summary_path,
        spark_summary_path,
        atol=atol,
    )
    if not report.passed:
        raise ValueError(
            "DuckDB vs PySpark marker summary parity failed: "
            + "; ".join(report.mismatches)
        )
    return report
