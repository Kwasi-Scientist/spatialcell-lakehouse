"""Reusable, import-safe Bronze ingestion helpers for CELLxGENE H5AD datasets.

Importing this module performs no network requests, package installation, Drive
mounts, or filesystem writes. Optional ``cellxgene_census`` access is imported
lazily inside the live metadata and download helpers.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any


DEFAULT_SHA256_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB streaming buffer


@dataclass(frozen=True)
class DatasetMetadata:
    """Verified metadata snapshot for a single CELLxGENE dataset."""

    dataset_id: str
    organism: str | None = None
    tissue: str | None = None
    assay: str | None = None
    license: str | None = None
    collection_id: str | None = None
    collection_name: str | None = None
    dataset_title: str | None = None
    dataset_version: str | None = None
    file_size_bytes: int | None = None
    h5ad_url: str | None = None
    total_cell_count: int | None = None


@dataclass(frozen=True)
class BronzeManifest:
    """Immutable provenance record written alongside a verified Bronze H5AD."""

    dataset_id: str
    h5ad_filename: str
    h5ad_path: str
    byte_count: int
    sha256: str
    retrieved_at_utc: str
    source: str
    metadata_verified: bool
    reused_existing: bool
    metadata: dict[str, Any]


def manifest_path_for(h5ad_path: str | Path) -> Path:
    """Return the sibling JSON manifest path for a Bronze H5AD file."""
    target = Path(h5ad_path)
    return target.with_name(f"{target.name}.manifest.json")


def compute_sha256(
    file_path: str | Path,
    *,
    chunk_size: int = DEFAULT_SHA256_CHUNK_SIZE,
) -> str:
    """Compute a SHA-256 hex digest using bounded-memory streaming reads."""
    path = Path(file_path)
    # Fail loudly on invalid buffer sizes before opening the file handle.
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    digest = hashlib.sha256()
    # Stream in fixed-size chunks so multi-GB H5AD files never blow up RAM.
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset_metadata(
    metadata: DatasetMetadata,
    *,
    expected_dataset_id: str,
    expected_organism: str | None = None,
    expected_tissue: str | None = None,
    expected_assay: str | None = None,
) -> None:
    """Validate retrieved metadata against configured expectations.

    Raises ``ValueError`` on any mismatch so the pipeline never silently
    substitutes a different dataset.
    """
    # Enforce exact dataset ID match first to prevent silent substitution.
    if metadata.dataset_id != expected_dataset_id:
        raise ValueError(
            f"Dataset ID mismatch: expected {expected_dataset_id!r}, "
            f"got {metadata.dataset_id!r}"
        )

    # Check optional biological metadata expectations using case-insensitive substrings
    # (e.g., "Visium" matches "10x 3' Visium Spatial Gene Expression").
    checks = (
        ("organism", expected_organism, metadata.organism),
        ("tissue", expected_tissue, metadata.tissue),
        ("assay", expected_assay, metadata.assay),
    )
    for field_name, expected, actual in checks:
        if expected is None:
            continue
        if not actual:
            raise ValueError(
                f"Dataset metadata is missing required field '{field_name}' "
                f"(expected {expected!r})"
            )
        if expected.strip().lower() not in actual.strip().lower():
            raise ValueError(
                f"Dataset metadata mismatch for '{field_name}': expected "
                f"{expected!r}, got {actual!r}"
            )


def load_bronze_manifest(manifest_path: str | Path) -> BronzeManifest:
    """Load and parse an existing Bronze manifest JSON file."""
    path = Path(manifest_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Manifest JSON must be an object: {path}")
    return BronzeManifest(
        dataset_id=str(payload["dataset_id"]),
        h5ad_filename=str(payload["h5ad_filename"]),
        h5ad_path=str(payload["h5ad_path"]),
        byte_count=int(payload["byte_count"]),
        sha256=str(payload["sha256"]),
        retrieved_at_utc=str(payload["retrieved_at_utc"]),
        source=str(payload["source"]),
        metadata_verified=bool(payload["metadata_verified"]),
        reused_existing=bool(payload.get("reused_existing", False)),
        metadata=dict(payload.get("metadata", {})),
    )


def write_bronze_manifest(manifest: BronzeManifest, manifest_path: str | Path) -> Path:
    """Atomically serialize a :class:`BronzeManifest` as JSON."""
    target = Path(manifest_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Write to a sibling temp file first, then atomically replace so readers
    # never observe a half-written manifest JSON on crash or interrupt.
    tmp_path = target.with_name(f".{target.name}.tmp")
    try:
        tmp_path.write_text(
            json.dumps(asdict(manifest), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp_path, target)
    except Exception:
        # Clean up the partial temp file before propagating the failure.
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return target


def verify_existing_bronze_file(
    target_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    expected_dataset_id: str | None = None,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
) -> tuple[bool, str]:
    """Check whether an existing Bronze H5AD matches recorded integrity metadata."""
    # Step 1: Reject empty or missing Bronze files early.
    path = Path(target_path)
    if not path.is_file():
        return False, "file_missing"

    actual_bytes = path.stat().st_size
    if actual_bytes <= 0:
        return False, "file_empty"

    # Step 2: Load sibling manifest values as default integrity targets when present.
    resolved_manifest = (
        Path(manifest_path) if manifest_path is not None else manifest_path_for(path)
    )
    if resolved_manifest.is_file():
        manifest = load_bronze_manifest(resolved_manifest)
        if expected_dataset_id and manifest.dataset_id != expected_dataset_id:
            return False, "manifest_dataset_id_mismatch"
        expected_bytes = (
            manifest.byte_count if expected_bytes is None else expected_bytes
        )
        expected_sha256 = (
            manifest.sha256 if expected_sha256 is None else expected_sha256
        )

    # Step 3: Check exact byte count before paying the I/O cost of SHA-256 hashing.
    if expected_bytes is not None and actual_bytes != expected_bytes:
        return False, f"byte_count_mismatch:{actual_bytes}!={expected_bytes}"

    # Step 4: Verify cryptographic digest when available; fall back to bytes only if no digest exists.
    if expected_sha256 is not None:
        actual_sha = compute_sha256(path)
        if actual_sha.lower() != expected_sha256.strip().lower():
            return False, "sha256_mismatch"
        return True, "verified_sha256"

    if expected_bytes is not None:
        return True, "verified_bytes"

    return False, "missing_integrity_reference"


def download_h5ad_atomic(
    dataset_id: str,
    target_path: str | Path,
    *,
    downloader: Callable[[str, Path], None] | None = None,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
    metadata: DatasetMetadata | None = None,
    source: str = "cellxgene_census",
    force: bool = False,
) -> BronzeManifest:
    """Download a Bronze H5AD atomically or reuse a verified existing copy.

    - When ``target_path`` already exists and passes integrity verification
      (and ``force`` is ``False``), it is reused without re-downloading.
    - When ``target_path`` already exists but fails integrity verification and
      ``force`` is ``False``, a ``ValueError`` is raised instead of silently
      overwriting raw data.
    - New downloads go to a sibling ``.part`` file, are validated for size and
      SHA-256 before promotion, and are moved into place via ``os.replace``.
    """
    if not dataset_id or not dataset_id.strip():
        raise ValueError("dataset_id must be a non-empty string")

    target = Path(target_path).resolve()
    manifest_file = manifest_path_for(target)

    # Fast path: reuse an existing Bronze file only if it passes integrity checks.
    # Refuse to silently overwrite an unverified file to protect immutable raw data.
    if target.exists() and not force:
        ok, reason = verify_existing_bronze_file(
            target,
            manifest_path=manifest_file,
            expected_dataset_id=dataset_id,
            expected_bytes=expected_bytes,
            expected_sha256=expected_sha256,
        )
        if ok:
            existing = load_bronze_manifest(manifest_file) if manifest_file.is_file() else None
            return BronzeManifest(
                dataset_id=dataset_id,
                h5ad_filename=target.name,
                h5ad_path=str(target),
                byte_count=target.stat().st_size,
                sha256=existing.sha256 if existing else compute_sha256(target),
                retrieved_at_utc=(
                    existing.retrieved_at_utc
                    if existing
                    else datetime.now(timezone.utc).isoformat()
                ),
                source=existing.source if existing else source,
                metadata_verified=metadata is not None or (
                    existing.metadata_verified if existing else False
                ),
                reused_existing=True,
                metadata=asdict(metadata) if metadata else (
                    existing.metadata if existing else {}
                ),
            )
        raise ValueError(
            f"Existing Bronze file {target} could not be verified ({reason}); "
            "refusing to overwrite raw data silently. Pass force=True to replace."
        )

    # Download path: write into a sibling .part file so interrupted transfers never
    # masquerade as valid Bronze H5AD files at the final path.
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.part")
    download_fn = downloader if downloader is not None else _default_cellxgene_downloader

    try:
        # Remove any stale partial download from a previous failed attempt.
        if tmp_path.exists():
            tmp_path.unlink()
        download_fn(dataset_id, tmp_path)

        # Verify file exists, is non-empty, and matches expected byte count before hashing.
        if not tmp_path.is_file():
            raise RuntimeError(
                f"Downloader did not create expected temporary file: {tmp_path}"
            )
        byte_count = tmp_path.stat().st_size
        if byte_count <= 0:
            raise ValueError(f"Downloaded file is empty: {tmp_path}")
        if expected_bytes is not None and byte_count != expected_bytes:
            raise ValueError(
                f"Downloaded byte count mismatch: expected {expected_bytes}, "
                f"got {byte_count}"
            )

        # Compute streaming SHA-256 and validate before promoting into Bronze.
        sha256_hex = compute_sha256(tmp_path)
        if (
            expected_sha256 is not None
            and sha256_hex.lower() != expected_sha256.strip().lower()
        ):
            raise ValueError(
                f"Downloaded SHA-256 mismatch: expected {expected_sha256}, "
                f"got {sha256_hex}"
            )

        # Atomic rename into final Bronze location.
        os.replace(tmp_path, target)
    except Exception:
        # Always clean up the temporary .part file on any failure.
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    manifest = BronzeManifest(
        dataset_id=dataset_id,
        h5ad_filename=target.name,
        h5ad_path=str(target),
        byte_count=byte_count,
        sha256=sha256_hex,
        retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
        source=source,
        metadata_verified=metadata is not None,
        reused_existing=False,
        metadata=asdict(metadata) if metadata else {},
    )
    write_bronze_manifest(manifest, manifest_file)
    return manifest


def fetch_live_dataset_metadata(dataset_id: str) -> DatasetMetadata:
    """Query CELLxGENE Census metadata for ``dataset_id``.

    Requires the optional ``cellxgene_census`` package and network access.
    """
    try:
        import cellxgene_census
    except ImportError as exc:
        raise ImportError(
            "cellxgene_census is required to query live CELLxGENE metadata. "
            "Install it in Colab or your local environment before running public_data mode."
        ) from exc

    with cellxgene_census.open_soma() as census:
        datasets_df = (
            census["census_info"]["datasets"]
            .read(value_filter=f"dataset_id == '{dataset_id}'")
            .concat()
            .to_pandas()
        )

    if datasets_df.empty:
        raise LookupError(f"CELLxGENE dataset not found in census: {dataset_id}")
    if len(datasets_df) > 1:
        raise ValueError(
            f"Expected one census row for dataset_id {dataset_id!r}, "
            f"got {len(datasets_df)}"
        )

    row = datasets_df.iloc[0]
    return DatasetMetadata(
        dataset_id=str(row["dataset_id"]),
        collection_id=str(row["collection_id"]) if "collection_id" in row else None,
        collection_name=str(row["collection_name"]) if "collection_name" in row else None,
        dataset_title=str(row["dataset_title"]) if "dataset_title" in row else None,
        dataset_version=(
            str(row["dataset_version_id"]) if "dataset_version_id" in row else None
        ),
        h5ad_url=str(row["dataset_h5ad_path"]) if "dataset_h5ad_path" in row else None,
        total_cell_count=(
            int(row["dataset_total_cell_count"])
            if "dataset_total_cell_count" in row
            else None
        ),
    )


def _default_cellxgene_downloader(dataset_id: str, dest_path: Path) -> None:
    try:
        import cellxgene_census
    except ImportError as exc:
        raise ImportError(
            "cellxgene_census is required to download public H5AD datasets."
        ) from exc
    cellxgene_census.download_source_h5ad(dataset_id, to_path=str(dest_path))
