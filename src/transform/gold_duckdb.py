"""Build Gold-layer analytical Parquet tables from Silver tables using DuckDB.

All summaries preserve Visium spot semantics (spots, not individual cells) and
keep implicit zeros inside per-sample eligible-spot denominators. Unmeasured
markers are marked ``unavailable`` with ``NULL`` rates rather than ``0%``.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.extract.silver_writer import DEFAULT_SILVER_FILENAMES


DEFAULT_GOLD_FILENAMES: dict[str, str] = {
    "marker_expression_summary": "marker_expression_summary.parquet",
    "compartment_scores": "spot_compartment_scores.parquet",
    "pipeline_metrics": "pipeline_run_metrics.parquet",
}


def build_gold_tables_duckdb(
    silver_dir: str | Path,
    gold_dir: str | Path,
    *,
    run_id: str = "local-run",
    source_mode: str = "fixture",
    sample_id_column: str = "sample_id",
    observation_id_column: str = "spot_id",
    expression_scale_status: str = "unknown_source_scale",
    score_transform: str = "source_scale_mean",
    min_coverage_threshold: float = 0.5,
    include_ambiguous_in_scores: bool = False,
    filter_in_tissue: bool = True,
    silver_filenames: Mapping[str, str] | None = None,
    gold_filenames: Mapping[str, str] | None = None,
) -> dict[str, Path]:
    """Generate the three Gold Parquet tables from validated Silver Parquet files.

    Raises ``ValueError`` for invalid scoring parameters and
    ``FileNotFoundError`` if required Silver inputs are missing.
    """
    # Lazy import keeps module import side-effect free.
    import duckdb

    # Validate scoring parameters upfront before reading any Parquet files.
    if score_transform not in {"source_scale_mean", "log1p_mean"}:
        raise ValueError(
            "score_transform must be 'source_scale_mean' or 'log1p_mean', "
            f"got {score_transform!r}"
        )
    if not (0.0 <= min_coverage_threshold <= 1.0):
        raise ValueError(
            "min_coverage_threshold must be between 0.0 and 1.0 inclusive, "
            f"got {min_coverage_threshold!r}"
        )

    s_dir = Path(silver_dir)
    g_dir = Path(gold_dir)
    s_names = dict(DEFAULT_SILVER_FILENAMES)
    if silver_filenames is not None:
        s_names.update(silver_filenames)
    g_names = dict(DEFAULT_GOLD_FILENAMES)
    if gold_filenames is not None:
        g_names.update(gold_filenames)

    # Fail loudly if any Silver input table is missing.
    s_paths = {k: s_dir / v for k, v in s_names.items()}
    missing = [str(p) for p in s_paths.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required Silver Parquet input(s): " + ", ".join(missing)
        )

    g_dir.mkdir(parents=True, exist_ok=True)
    obs_p = _sql_path(s_paths["observations"])
    var_p = _sql_path(s_paths["variables"])
    expr_p = _sql_path(s_paths["marker_expression"])
    audit_p = _sql_path(s_paths["marker_audit"])

    out_summary = g_dir / g_names["marker_expression_summary"]
    out_scores = g_dir / g_names["compartment_scores"]
    out_metrics = g_dir / g_names["pipeline_metrics"]

    # Pre-build SQL fragments for the declared transform and ambiguous-marker policy.
    expr_transform_sql = (
        "ln(1.0 + GREATEST(spot_marker_expr, 0.0))"
        if score_transform == "log1p_mean"
        else "spot_marker_expr"
    )
    allowed_statuses_sql = (
        "('matched', 'matched_ambiguous')"
        if include_ambiguous_in_scores
        else "('matched')"
    )
    generated_at = datetime.now(timezone.utc).isoformat()

    # Use an in-memory DuckDB engine; write each Gold Parquet directly via COPY ... TO.
    con = duckdb.connect(database=":memory:")
    try:
        # Detect whether obs.parquet includes a Visium `in_tissue` flag so off-tissue
        # bare-slide grid spots (in_tissue == 0) can be excluded from Gold denominators
        # without modifying the complete Silver obs/spatial tables.
        obs_columns = {
            str(row[0])
            for row in con.execute(
                f"DESCRIBE SELECT * FROM read_parquet('{obs_p}')"
            ).fetchall()
        }
        apply_in_tissue = bool(filter_in_tissue and "in_tissue" in obs_columns)
        eligible_where_sql = (
            "WHERE CAST(in_tissue AS INTEGER) = 1" if apply_in_tissue else ""
        )

        # 1. Per-sample marker expression summary.
        # - `eligible_obs` restricts to in-tissue spots when `in_tissue` is present.
        # - `samples` counts all eligible spots per sample (including implicit zeros).
        # - `spot_marker` collapses multi-feature ambiguous symbols per (spot, symbol)
        #   so a spot expressing two Ensembl rows for one symbol is counted once.
        # - Unmatched markers return NULL metrics with availability_status='unavailable'.
        con.execute(
            f"""
            COPY (
              WITH eligible_obs AS (
                SELECT * FROM read_parquet('{obs_p}')
                {eligible_where_sql}
              ),
              samples AS (
                SELECT
                  {sample_id_column} AS sample_id,
                  COUNT(DISTINCT {observation_id_column}) AS n_eligible_spots
                FROM eligible_obs
                GROUP BY {sample_id_column}
              ),
              requested AS (
                SELECT
                  requested_marker,
                  MAX(match_status) AS match_status,
                  MAX(n_matched_features) AS n_matched_features
                FROM read_parquet('{audit_p}')
                GROUP BY requested_marker
              ),
              spot_marker AS (
                SELECT
                  o.{sample_id_column} AS sample_id,
                  e.{observation_id_column} AS spot_id,
                  e.gene_symbol AS requested_marker,
                  SUM(e.expression) AS spot_marker_expr
                FROM read_parquet('{expr_p}') e
                INNER JOIN eligible_obs o
                  ON e.{observation_id_column} = o.{observation_id_column}
                GROUP BY o.{sample_id_column}, e.{observation_id_column}, e.gene_symbol
              ),
              agg AS (
                SELECT
                  sample_id,
                  requested_marker,
                  COUNT(DISTINCT CASE WHEN spot_marker_expr > 0 THEN spot_id END) AS n_positive_spots,
                  SUM(spot_marker_expr) AS sum_expression,
                  AVG(CASE WHEN spot_marker_expr > 0 THEN spot_marker_expr END) AS mean_expression_positive_spots
                FROM spot_marker
                GROUP BY sample_id, requested_marker
              )
              SELECT
                s.sample_id,
                r.requested_marker,
                r.match_status,
                r.n_matched_features,
                CASE
                  WHEN r.match_status = 'unmatched' THEN 'unavailable'
                  WHEN r.match_status = 'matched_ambiguous' THEN 'measured_ambiguous'
                  ELSE 'measured'
                END AS availability_status,
                s.n_eligible_spots,
                CASE
                  WHEN r.match_status = 'unmatched' THEN NULL
                  ELSE COALESCE(a.n_positive_spots, 0)
                END AS n_positive_spots,
                CASE
                  WHEN r.match_status = 'unmatched' THEN NULL
                  ELSE ROUND(100.0 * COALESCE(a.n_positive_spots, 0) / s.n_eligible_spots, 4)
                END AS detection_rate_pct,
                CASE
                  WHEN r.match_status = 'unmatched' THEN NULL
                  ELSE COALESCE(a.sum_expression, 0.0) / s.n_eligible_spots
                END AS mean_expression_all_spots,
                CASE
                  WHEN r.match_status = 'unmatched' THEN NULL
                  ELSE a.mean_expression_positive_spots
                END AS mean_expression_positive_spots,
                '{expression_scale_status}' AS expression_scale_status
              FROM samples s
              CROSS JOIN requested r
              LEFT JOIN agg a
                ON s.sample_id = a.sample_id
               AND r.requested_marker = a.requested_marker
              ORDER BY s.sample_id, r.requested_marker
            ) TO '{_sql_path(out_summary)}' (FORMAT PARQUET, COMPRESSION SNAPPY)
            """
        )

        # 2. Spot-level compartment enrichment scores.
        # - Scores are mean transformed expression over measured markers in each group.
        # - Zero-only spots remain in the output with compartment_score = 0.0 when scored.
        # - Groups below min_coverage_threshold receive is_scored = FALSE and NULL score.
        con.execute(
            f"""
            COPY (
              WITH eligible_obs AS (
                SELECT * FROM read_parquet('{obs_p}')
                {eligible_where_sql}
              ),
              group_markers AS (
                SELECT
                  panel_type,
                  group_name,
                  COUNT(*) AS n_requested_markers,
                  SUM(CASE WHEN match_status IN {allowed_statuses_sql} THEN 1 ELSE 0 END) AS n_measured_markers
                FROM read_parquet('{audit_p}')
                GROUP BY panel_type, group_name
              ),
              eligible_group_markers AS (
                SELECT DISTINCT
                  panel_type,
                  group_name,
                  requested_marker
                FROM read_parquet('{audit_p}')
                WHERE match_status IN {allowed_statuses_sql}
              ),
              spot_marker AS (
                SELECT
                  e.{observation_id_column} AS spot_id,
                  e.gene_symbol AS requested_marker,
                  SUM(e.expression) AS spot_marker_expr
                FROM read_parquet('{expr_p}') e
                GROUP BY e.{observation_id_column}, e.gene_symbol
              ),
              spot_group_sum AS (
                SELECT
                  o.{observation_id_column} AS spot_id,
                  o.{sample_id_column} AS sample_id,
                  eg.panel_type,
                  eg.group_name,
                  SUM(COALESCE({expr_transform_sql}, 0.0)) AS group_expr_sum
                FROM eligible_obs o
                CROSS JOIN eligible_group_markers eg
                LEFT JOIN spot_marker sm
                  ON o.{observation_id_column} = sm.spot_id
                 AND eg.requested_marker = sm.requested_marker
                GROUP BY o.{observation_id_column}, o.{sample_id_column}, eg.panel_type, eg.group_name
              )
              SELECT
                o.{observation_id_column} AS spot_id,
                o.{sample_id_column} AS sample_id,
                gm.panel_type,
                gm.group_name,
                gm.n_requested_markers,
                gm.n_measured_markers,
                CAST(gm.n_measured_markers AS DOUBLE) / gm.n_requested_markers AS marker_coverage_ratio,
                {min_coverage_threshold} AS min_coverage_threshold,
                (
                  gm.n_measured_markers > 0
                  AND (CAST(gm.n_measured_markers AS DOUBLE) / gm.n_requested_markers) >= {min_coverage_threshold}
                ) AS is_scored,
                CASE
                  WHEN gm.n_measured_markers > 0
                   AND (CAST(gm.n_measured_markers AS DOUBLE) / gm.n_requested_markers) >= {min_coverage_threshold}
                  THEN COALESCE(sg.group_expr_sum, 0.0) / gm.n_measured_markers
                  ELSE NULL
                END AS compartment_score,
                '{score_transform}' AS score_transform,
                'n_measured_markers_in_group' AS score_denominator,
                '{expression_scale_status}' AS expression_scale_status
              FROM eligible_obs o
              CROSS JOIN group_markers gm
              LEFT JOIN spot_group_sum sg
                ON o.{observation_id_column} = sg.spot_id
               AND gm.panel_type = sg.panel_type
               AND gm.group_name = sg.group_name
              ORDER BY o.{sample_id_column}, o.{observation_id_column}, gm.panel_type, gm.group_name
            ) TO '{_sql_path(out_scores)}' (FORMAT PARQUET, COMPRESSION SNAPPY)
            """
        )

        # 3. Single-row pipeline run audit table referencing both total Silver obs and eligible tissue spots.
        con.execute(
            f"""
            COPY (
              WITH eligible_obs AS (
                SELECT * FROM read_parquet('{obs_p}')
                {eligible_where_sql}
              ),
              marker_counts AS (
                SELECT
                  requested_marker,
                  MAX(match_status) AS match_status
                FROM read_parquet('{audit_p}')
                GROUP BY requested_marker
              )
              SELECT
                '{run_id}' AS run_id,
                '{generated_at}' AS generated_at_utc,
                '{source_mode}' AS source_mode,
                '{expression_scale_status}' AS expression_scale_status,
                (SELECT COUNT(DISTINCT {sample_id_column}) FROM eligible_obs) AS n_samples,
                (SELECT COUNT(*) FROM read_parquet('{obs_p}')) AS n_obs,
                (SELECT COUNT(*) FROM eligible_obs) AS n_eligible_spots,
                {str(apply_in_tissue).upper()} AS in_tissue_filter_applied,
                (SELECT COUNT(*) FROM read_parquet('{var_p}')) AS n_vars,
                (SELECT COUNT(*) FROM read_parquet('{expr_p}')) AS n_nonzero_marker_entries,
                (SELECT COUNT(*) FROM marker_counts) AS n_requested_markers_unique,
                (SELECT COUNT(*) FROM marker_counts WHERE match_status = 'matched') AS n_matched_markers_unique,
                (SELECT COUNT(*) FROM marker_counts WHERE match_status = 'matched_ambiguous') AS n_ambiguous_markers_unique,
                (SELECT COUNT(*) FROM marker_counts WHERE match_status = 'unmatched') AS n_unmatched_markers_unique,
                (SELECT COUNT(*) FROM read_parquet('{_sql_path(out_summary)}')) AS n_summary_rows,
                (SELECT COUNT(*) FROM read_parquet('{_sql_path(out_scores)}')) AS n_compartment_score_rows,
                '{score_transform}' AS score_transform,
                {min_coverage_threshold} AS min_coverage_threshold
            ) TO '{_sql_path(out_metrics)}' (FORMAT PARQUET, COMPRESSION SNAPPY)
            """
        )
    finally:
        con.close()

    return {
        "marker_expression_summary": out_summary,
        "compartment_scores": out_scores,
        "pipeline_metrics": out_metrics,
    }


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")
