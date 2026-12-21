"""Unit tests for import-safe, atomic Bronze CELLxGENE ingestion helpers."""

from __future__ import annotations

import builtins
import hashlib
import json
import sys
import types
from pathlib import Path

import pytest

import src.ingest.cellxgene as cellxgene_module
from src.ingest.cellxgene import (
    DatasetMetadata,
    compute_sha256,
    download_h5ad_atomic,
    fetch_live_dataset_metadata,
    manifest_path_for,
    validate_dataset_metadata,
)


DATASET_ID = "a0805e92-3d1f-4866-af5c-5b903c6d910b"
SAMPLE_BYTES = b"synthetic-h5ad-bronze-payload"


def _expected_sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_validate_dataset_metadata_accepts_matching_fields() -> None:
    metadata = DatasetMetadata(
        dataset_id=DATASET_ID,
        organism="Homo sapiens",
        tissue="liver",
        assay="10x 3' Visium Spatial Gene Expression",
    )

    validate_dataset_metadata(
        metadata,
        expected_dataset_id=DATASET_ID,
        expected_organism="Homo sapiens",
        expected_tissue="liver",
        expected_assay="Visium",
    )


def test_validate_dataset_metadata_rejects_mismatch() -> None:
    metadata = DatasetMetadata(
        dataset_id=DATASET_ID,
        organism="Mus musculus",
        tissue="liver",
    )

    with pytest.raises(ValueError, match="organism"):
        validate_dataset_metadata(
            metadata,
            expected_dataset_id=DATASET_ID,
            expected_organism="Homo sapiens",
        )


def test_download_h5ad_atomic_writes_file_and_manifest(tmp_path: Path) -> None:
    target = tmp_path / "bronze" / "liver_visium.h5ad"
    calls: list[str] = []

    def fake_downloader(dataset_id: str, dest: Path) -> None:
        calls.append(dataset_id)
        dest.write_bytes(SAMPLE_BYTES)

    metadata = DatasetMetadata(dataset_id=DATASET_ID, organism="Homo sapiens", tissue="liver")
    manifest = download_h5ad_atomic(
        DATASET_ID,
        target,
        downloader=fake_downloader,
        expected_bytes=len(SAMPLE_BYTES),
        expected_sha256=_expected_sha256(SAMPLE_BYTES),
        metadata=metadata,
    )

    assert calls == [DATASET_ID]
    assert target.read_bytes() == SAMPLE_BYTES
    assert not target.with_name(f".{target.name}.part").exists()
    assert manifest.reused_existing is False
    assert manifest.metadata_verified is True
    assert manifest.byte_count == len(SAMPLE_BYTES)
    assert manifest.sha256 == _expected_sha256(SAMPLE_BYTES)

    manifest_file = manifest_path_for(target)
    assert manifest_file.is_file()
    saved = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert saved["sha256"] == _expected_sha256(SAMPLE_BYTES)


def test_download_h5ad_atomic_reuses_verified_file(tmp_path: Path) -> None:
    target = tmp_path / "bronze" / "liver_visium.h5ad"
    calls = 0

    def fake_downloader(dataset_id: str, dest: Path) -> None:
        nonlocal calls
        calls += 1
        dest.write_bytes(SAMPLE_BYTES)

    download_h5ad_atomic(DATASET_ID, target, downloader=fake_downloader)
    reused = download_h5ad_atomic(DATASET_ID, target, downloader=fake_downloader)

    assert calls == 1
    assert reused.reused_existing is True
    assert reused.sha256 == _expected_sha256(SAMPLE_BYTES)


def test_download_h5ad_atomic_cleans_temp_file_on_sha_mismatch(tmp_path: Path) -> None:
    target = tmp_path / "bronze" / "liver_visium.h5ad"

    def bad_downloader(dataset_id: str, dest: Path) -> None:
        dest.write_bytes(b"corrupted-payload")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_h5ad_atomic(
            DATASET_ID,
            target,
            downloader=bad_downloader,
            expected_sha256="0" * 64,
        )

    assert not target.exists()
    assert not target.with_name(f".{target.name}.part").exists()
    assert not manifest_path_for(target).exists()


def test_download_h5ad_atomic_refuses_silent_overwrite_of_unverified_file(
    tmp_path: Path,
) -> None:
    target = tmp_path / "bronze" / "liver_visium.h5ad"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"preexisting-unverified")

    with pytest.raises(ValueError, match="refusing to overwrite"):
        download_h5ad_atomic(
            DATASET_ID,
            target,
            downloader=lambda _, dest: dest.write_bytes(SAMPLE_BYTES),
        )

    assert target.read_bytes() == b"preexisting-unverified"


def test_compute_sha256_streams_across_multiple_chunks(tmp_path: Path) -> None:
    target = tmp_path / "payload.bin"
    payload = b"abcdefghij" * 10
    target.write_bytes(payload)

    assert compute_sha256(target, chunk_size=7) == _expected_sha256(payload)


def test_module_execution_performs_no_file_io_or_network_imports(monkeypatch) -> None:
    module_path = Path(cellxgene_module.__file__)
    source = module_path.read_text(encoding="utf-8")
    code = compile(source, str(module_path), "exec")

    def reject_io(*args, **kwargs):
        raise AssertionError("cellxgene module attempted unexpected I/O on import")

    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.startswith("cellxgene_census"):
            raise AssertionError("cellxgene_census must be imported lazily")
        return real_import(name, *args, **kwargs)

    isolated_module = types.ModuleType("isolated_cellxgene")
    isolated_module.__file__ = str(module_path)

    with monkeypatch.context() as ctx:
        ctx.setattr(builtins, "open", reject_io)
        ctx.setattr(Path, "open", reject_io)
        ctx.setattr(builtins, "__import__", guarded_import)
        ctx.setitem(sys.modules, "isolated_cellxgene", isolated_module)
        exec(code, isolated_module.__dict__)


def test_fetch_live_dataset_metadata_uses_collection_fast_path() -> None:
    requested_urls: list[str] = []

    def fake_get_json(url: str, timeout: float) -> object:
        requested_urls.append(url)
        return {
            "name": "Andrews et al. human liver collection",
            "datasets": [
                {
                    "dataset_id": DATASET_ID,
                    "dataset_version_id": "1d929cac-aba7-4346-a95c-f7c32f148221",
                    "title": "Visium spatial data from liver; sample PSC011_D1",
                    "organism": [{"label": "Homo sapiens"}],
                    "tissue": [{"label": "caudate lobe of liver"}],
                    "assay": [{"label": "Visium Spatial Gene Expression V1"}],
                    "cell_count": 4992,
                    "assets": [
                        {
                            "filetype": "H5AD",
                            "filesize": 44579452,
                            "url": "https://datasets.cellxgene.cziscience.com/1d929cac.h5ad",
                        }
                    ],
                }
            ],
        }

    meta = fetch_live_dataset_metadata(
        DATASET_ID,
        collection_id="0c8a364b-97b5-4cc8-a593-23c38c6f0ac5",
        http_get_json=fake_get_json,
    )

    assert len(requested_urls) == 1
    assert requested_urls[0].endswith("/collections/0c8a364b-97b5-4cc8-a593-23c38c6f0ac5")
    assert meta.organism == "Homo sapiens"
    assert meta.tissue == "caudate lobe of liver"
    assert meta.assay == "Visium Spatial Gene Expression V1"
    assert meta.file_size_bytes == 44579452
    assert meta.total_cell_count == 4992
    assert meta.h5ad_url == "https://datasets.cellxgene.cziscience.com/1d929cac.h5ad"


def test_fetch_live_dataset_metadata_falls_back_to_datasets_index_and_raises_when_absent() -> None:
    def fake_get_json(url: str, timeout: float) -> object:
        if "/collections/" in url:
            return {"name": "Other collection", "datasets": []}
        return []

    with pytest.raises(LookupError, match="not found via Curation API"):
        fetch_live_dataset_metadata(
            DATASET_ID,
            collection_id="0c8a364b-97b5-4cc8-a593-23c38c6f0ac5",
            http_get_json=fake_get_json,
        )


def test_download_h5ad_atomic_enforces_metadata_file_size_bytes(tmp_path: Path) -> None:
    target = tmp_path / "bronze" / "liver_visium.h5ad"
    metadata = DatasetMetadata(dataset_id=DATASET_ID, file_size_bytes=999999)

    with pytest.raises(ValueError, match="byte count mismatch"):
        download_h5ad_atomic(
            DATASET_ID,
            target,
            downloader=lambda _, dest: dest.write_bytes(SAMPLE_BYTES),
            metadata=metadata,
        )

    assert not target.exists()
