"""Tests for bounded-memory AnnSQL metadata cross-check and explicit fallback."""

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

import src.extract.annsql_probe as annsql_probe_module
from src.extract.annsql_probe import (
    assert_annsql_crosscheck_passed,
    estimate_dense_matrix_bytes,
    run_annsql_metadata_crosscheck,
)
from src.extract.gene_annotations import annotate_gene_names
from src.extract.marker_matrix import extract_marker_matrix


GENERAL_PANEL = {
    "Hepatocyte": ("ALB",),
    "Endothelial": ("PECAM1",),
}
SPECIFIC_PANEL = {
    "P-Hepato": ("ALB",),
}


@pytest.fixture
def marker_subset_fixture() -> AnnData:
    """Build an annotated, marker-sliced multi-sample sparse AnnData fixture."""
    spot_ids = ["S1:A", "S1:B", "S2:A"]
    obs = pd.DataFrame(
        {
            "spot_id": spot_ids,
            "sample_id": pd.Categorical(["S1", "S1", "S2"]),
            "in_tissue": [1, 1, 0],
        },
        index=spot_ids,
    )
    var = pd.DataFrame(
        {"feature_name": ["ALB", "PECAM1", "NONMARKER"]},
        index=["ENSG_ALB", "ENSG_PECAM1", "ENSG_OTHER"],
    )
    matrix = sparse.csr_matrix(
        np.array([[3.0, 1.0, 0.0], [0.0, 2.0, 5.0], [4.0, 0.0, 0.0]], dtype=np.float32)
    )
    adata = AnnData(X=matrix, obs=obs, var=var)
    annotated, _ = annotate_gene_names(adata, copy=True)
    marker_adata, _ = extract_marker_matrix(
        annotated,
        general_marker_genes=GENERAL_PANEL,
        specific_marker_genes=SPECIFIC_PANEL,
        copy=True,
    )
    return marker_adata


def test_annsql_crosscheck_with_injected_backend_preserves_caller_anndata(
    marker_subset_fixture: AnnData,
) -> None:
    pytest.importorskip("duckdb")
    import duckdb

    # Fake AnnSQL class mimicking real AnnSQL's in-place var mutation + DuckDB SQL query.
    class FakeAnnSQL:
        def __init__(self, *, adata: AnnData) -> None:
            adata.var["gene_names_orig"] = list(adata.var_names)
            self._con = duckdb.connect(database=":memory:")
            self._con.register("obs", adata.obs)
            self._con.register("var", adata.var)

        def query(self, sql: str) -> pd.DataFrame:
            return self._con.execute(sql).df()

    original_var_cols = tuple(marker_subset_fixture.var.columns)
    report = assert_annsql_crosscheck_passed(
        marker_subset_fixture,
        annsql_cls=FakeAnnSQL,
    )

    assert report.passed is True
    assert report.backend_used == "annsql"
    assert report.fallback_used is False
    assert report.fallback_reason is None
    assert report.anndata_n_obs == 3
    assert report.sql_n_obs == 3
    assert report.anndata_n_marker_vars == 2
    assert report.sql_n_marker_vars == 2
    assert report.sample_spot_counts == {"S1": 2, "S2": 1}
    # Verify caller's AnnData was NOT mutated by FakeAnnSQL.
    assert tuple(marker_subset_fixture.var.columns) == original_var_cols
    assert sparse.issparse(marker_subset_fixture.X)


def test_annsql_crosscheck_falls_back_explicitly_when_dense_budget_exceeded(
    marker_subset_fixture: AnnData,
) -> None:
    pytest.importorskip("duckdb")
    # Set budget to 8 bytes so 3 x 2 x 8 = 48 bytes triggers explicit fallback.
    report = assert_annsql_crosscheck_passed(
        marker_subset_fixture,
        max_dense_bytes=8,
        allow_fallback=True,
    )

    assert report.passed is True
    assert report.backend_used == "duckdb_fallback"
    assert report.fallback_used is True
    assert report.fallback_reason is not None
    assert "estimated_dense_bytes_exceeds_budget" in report.fallback_reason
    assert report.sample_spot_counts == {"S1": 2, "S2": 1}

    # With allow_fallback=False, exceeding dense budget must raise MemoryError.
    with pytest.raises(MemoryError, match="Refusing to pass matrix to AnnSQL"):
        run_annsql_metadata_crosscheck(
            marker_subset_fixture,
            max_dense_bytes=8,
            allow_fallback=False,
        )


def test_annsql_crosscheck_detects_key_mismatch(
    marker_subset_fixture: AnnData,
) -> None:
    class BrokenAnnSQL:
        def __init__(self, *, adata: AnnData) -> None:
            pass

        def query(self, sql: str) -> pd.DataFrame:
            if "FROM obs GROUP BY" in sql:
                return pd.DataFrame({"sample_id": ["S1"], "n_spots": [99]})
            if "FROM obs" in sql:
                return pd.DataFrame({"spot_id": ["WRONG_SPOT"]})
            return pd.DataFrame({"ensembl_id": ["ENSG_ALB", "ENSG_PECAM1"]})

    with pytest.raises(ValueError, match="obs_row_count_mismatch"):
        assert_annsql_crosscheck_passed(
            marker_subset_fixture,
            annsql_cls=BrokenAnnSQL,
            allow_fallback=False,
        )


def test_estimate_dense_matrix_bytes_and_lazy_import_isolation(monkeypatch) -> None:
    assert estimate_dense_matrix_bytes(4992, 259, itemsize=8) == 4992 * 259 * 8

    module_path = Path(annsql_probe_module.__file__)
    source = module_path.read_text(encoding="utf-8")
    code = compile(source, str(module_path), "exec")

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith("AnnSQL") or name.startswith("duckdb"):
            raise AssertionError(f"{name} must be imported lazily")
        return real_import(name, *args, **kwargs)

    isolated = types.ModuleType("isolated_annsql_probe")
    isolated.__file__ = str(module_path)

    with monkeypatch.context() as ctx:
        ctx.setattr(builtins, "__import__", guarded_import)
        ctx.setitem(sys.modules, "isolated_annsql_probe", isolated)
        exec(code, isolated.__dict__)


def test_live_annsql_backend_crosscheck_when_installed(
    marker_subset_fixture: AnnData,
) -> None:
    pytest.importorskip("AnnSQL")
    report = assert_annsql_crosscheck_passed(
        marker_subset_fixture,
        allow_fallback=False,
    )

    assert report.passed is True
    assert report.backend_used == "annsql"
    assert report.fallback_used is False
    assert report.sample_spot_counts == {"S1": 2, "S2": 1}
