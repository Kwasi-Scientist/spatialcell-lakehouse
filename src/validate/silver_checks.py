"""DuckDB-backed integrity validation for published Silver Parquet tables."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from src.extract.silver_writer import DEFAULT_SILVER_FILENAMES


@dataclass(frozen=True)
class CheckResult:
    """Single named validation check outcome."""

    name: str
    passed: bool
    expected: str
    actual: str
    detail: str = ""


@dataclass(frozen=True)
class SilverValidationReport:
    """Aggregate result of validating the five Silver Parquet tables."""

    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        """Return True only when every individual check passed."""
        return all(check.passed for check in self.checks)

    @property
    def failed_checks(self) -> tuple[CheckResult, ...]:
        """Return only checks that failed."""
        return tuple(check for check in self.checks if not check.passed)


def validate_silver_tables(
    silver_dir: str | Path,
    *,
    expected_n_obs: int | None = None,
    expected_n_vars: int | None = None,
    expected_n_nonzero: int | None = None,
    observation_id_column: str = "spot_id",
    ensembl_id_column: str = "ensembl_id",
    filenames: Mapping[str, str] | None = None,
) -> SilverValidationReport:
    """Read back Silver Parquet tables with DuckDB and check contract invariants."""
    # Lazy import keeps module import lightweight and side-effect free.
    import duckdb

    base_dir = Path(silver_dir)
    names = dict(DEFAULT_SILVER_FILENAMES)
    if filenames is not None:
        names.update(filenames)

    # Confirm all five contracted Parquet files exist before opening DuckDB.
    paths = {key: base_dir / filename for key, filename in names.items()}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required Silver Parquet file(s): " + ", ".join(missing)
        )

    obs_p = _sql_path(paths["observations"])
    var_p = _sql_path(paths["variables"])
    spatial_p = _sql_path(paths["spatial_coordinates"])
    expr_p = _sql_path(paths["marker_expression"])
    audit_p = _sql_path(paths["marker_audit"])

    checks: list[CheckResult] = []
    # Use an in-memory DuckDB connection so validation leaves zero temp DB artifacts.
    con = duckdb.connect(database=":memory:")
    try:
        # 1. Read-back row counts from the serialized Parquet files themselves.
        obs_count = _scalar(con, f"SELECT COUNT(*) FROM read_parquet('{obs_p}')")
        var_count = _scalar(con, f"SELECT COUNT(*) FROM read_parquet('{var_p}')")
        spatial_count = _scalar(con, f"SELECT COUNT(*) FROM read_parquet('{spatial_p}')")
        expr_count = _scalar(con, f"SELECT COUNT(*) FROM read_parquet('{expr_p}')")
        audit_count = _scalar(con, f"SELECT COUNT(*) FROM read_parquet('{audit_p}')")

        if expected_n_obs is not None:
            checks.append(
                CheckResult(
                    name="obs_row_count",
                    passed=obs_count == expected_n_obs,
                    expected=str(expected_n_obs),
                    actual=str(obs_count),
                )
            )
            checks.append(
                CheckResult(
                    name="spatial_row_count",
                    passed=spatial_count == expected_n_obs,
                    expected=str(expected_n_obs),
                    actual=str(spatial_count),
                )
            )
        if expected_n_vars is not None:
            checks.append(
                CheckResult(
                    name="var_row_count",
                    passed=var_count == expected_n_vars,
                    expected=str(expected_n_vars),
                    actual=str(var_count),
                )
            )
        if expected_n_nonzero is not None:
            checks.append(
                CheckResult(
                    name="marker_expression_row_count",
                    passed=expr_count == expected_n_nonzero,
                    expected=str(expected_n_nonzero),
                    actual=str(expr_count),
                )
            )

        checks.append(
            CheckResult(
                name="marker_audit_non_empty",
                passed=audit_count > 0,
                expected="> 0",
                actual=str(audit_count),
            )
        )

        # 2. Primary-key and composite-key uniqueness checks (COUNT - COUNT(DISTINCT)).
        dup_obs = _scalar(
            con,
            f"SELECT COUNT(*) - COUNT(DISTINCT {observation_id_column}) "
            f"FROM read_parquet('{obs_p}')",
        )
        checks.append(
            CheckResult(
                name="obs_unique_spot_id",
                passed=dup_obs == 0,
                expected="0",
                actual=str(dup_obs),
            )
        )

        dup_var = _scalar(
            con,
            f"SELECT COUNT(*) - COUNT(DISTINCT {ensembl_id_column}) "
            f"FROM read_parquet('{var_p}')",
        )
        checks.append(
            CheckResult(
                name="var_unique_ensembl_id",
                passed=dup_var == 0,
                expected="0",
                actual=str(dup_var),
            )
        )

        dup_spatial = _scalar(
            con,
            f"SELECT COUNT(*) - COUNT(DISTINCT {observation_id_column}) "
            f"FROM read_parquet('{spatial_p}')",
        )
        checks.append(
            CheckResult(
                name="spatial_unique_spot_id",
                passed=dup_spatial == 0,
                expected="0",
                actual=str(dup_spatial),
            )
        )

        dup_expr = _scalar(
            con,
            f"""
            SELECT COUNT(*) - COUNT(DISTINCT ({observation_id_column}, {ensembl_id_column}))
            FROM read_parquet('{expr_p}')
            """,
        )
        checks.append(
            CheckResult(
                name="marker_expression_unique_composite_key",
                passed=dup_expr == 0,
                expected="0",
                actual=str(dup_expr),
            )
        )

        # 3. Null, NaN, zero-value, and coordinate-finiteness checks.
        null_expr = _scalar(
            con,
            f"""
            SELECT COUNT(*) FROM read_parquet('{expr_p}')
            WHERE {observation_id_column} IS NULL
               OR {ensembl_id_column} IS NULL
               OR expression IS NULL
               OR isnan(expression)
            """,
        )
        checks.append(
            CheckResult(
                name="marker_expression_no_null_or_nan",
                passed=null_expr == 0,
                expected="0",
                actual=str(null_expr),
            )
        )

        zero_expr = _scalar(
            con,
            f"SELECT COUNT(*) FROM read_parquet('{expr_p}') WHERE expression = 0",
        )
        checks.append(
            CheckResult(
                name="marker_expression_nonzero_only",
                passed=zero_expr == 0,
                expected="0",
                actual=str(zero_expr),
            )
        )

        bad_coords = _scalar(
            con,
            f"""
            SELECT COUNT(*) FROM read_parquet('{spatial_p}')
            WHERE spatial_x IS NULL OR spatial_y IS NULL
               OR NOT isfinite(spatial_x) OR NOT isfinite(spatial_y)
            """,
        )
        checks.append(
            CheckResult(
                name="spatial_coordinates_finite",
                passed=bad_coords == 0,
                expected="0",
                actual=str(bad_coords),
            )
        )

        # 4. Referential-integrity checks: zero orphan foreign keys via LEFT JOIN ... IS NULL.
        orphan_spatial = _scalar(
            con,
            f"""
            SELECT COUNT(*) FROM read_parquet('{spatial_p}') s
            LEFT JOIN read_parquet('{obs_p}') o
              ON s.{observation_id_column} = o.{observation_id_column}
            WHERE o.{observation_id_column} IS NULL
            """,
        )
        checks.append(
            CheckResult(
                name="spatial_no_orphan_spot_ids",
                passed=orphan_spatial == 0,
                expected="0",
                actual=str(orphan_spatial),
            )
        )

        orphan_expr_obs = _scalar(
            con,
            f"""
            SELECT COUNT(*) FROM read_parquet('{expr_p}') e
            LEFT JOIN read_parquet('{obs_p}') o
              ON e.{observation_id_column} = o.{observation_id_column}
            WHERE o.{observation_id_column} IS NULL
            """,
        )
        checks.append(
            CheckResult(
                name="marker_expression_no_orphan_spot_ids",
                passed=orphan_expr_obs == 0,
                expected="0",
                actual=str(orphan_expr_obs),
            )
        )

        orphan_expr_var = _scalar(
            con,
            f"""
            SELECT COUNT(*) FROM read_parquet('{expr_p}') e
            LEFT JOIN read_parquet('{var_p}') v
              ON e.{ensembl_id_column} = v.{ensembl_id_column}
            WHERE v.{ensembl_id_column} IS NULL
            """,
        )
        checks.append(
            CheckResult(
                name="marker_expression_no_orphan_ensembl_ids",
                passed=orphan_expr_var == 0,
                expected="0",
                actual=str(orphan_expr_var),
            )
        )
    finally:
        con.close()

    return SilverValidationReport(checks=tuple(checks))


def assert_silver_valid(
    silver_dir: str | Path,
    **kwargs: object,
) -> SilverValidationReport:
    """Run :func:`validate_silver_tables` and raise ``ValueError`` on failure."""
    report = validate_silver_tables(silver_dir, **kwargs)  # type: ignore[arg-type]
    if not report.passed:
        summary = "; ".join(
            f"{c.name} (expected={c.expected}, actual={c.actual})"
            for c in report.failed_checks
        )
        raise ValueError(f"Silver table validation failed: {summary}")
    return report


def _scalar(con: object, query: str) -> int:
    result = con.execute(query).fetchone()  # type: ignore[attr-defined]
    if result is None:
        raise RuntimeError(f"Query returned no row: {query}")
    return int(result[0])


def _sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")
