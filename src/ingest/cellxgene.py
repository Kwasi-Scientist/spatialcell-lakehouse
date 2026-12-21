"""Reusable, import-safe Bronze ingestion helpers for CELLxGENE H5AD datasets.

Importing this module performs no network requests, package installation, Drive
mounts, or filesystem writes. Live metadata queries and H5AD downloads use
Python's standard-library ``urllib.request`` against the official CZ CELLxGENE
Discover Curation v1 REST API, avoiding heavyweight ``cellxgene-census``,
``tiledbsoma``, ``s3fs``, and ``fsspec`` dependency conflicts in Google Colab.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any
import urllib.request


DEFAULT_SHA256_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB streaming buffer
DEFAULT_DOWNLOAD_CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB HTTP stream buffer
CELLXGENE_CURATION_API_BASE = "https://api.cellxgene.cziscience.com/curation/v1"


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
    # (e.g., "liver" matches "caudate lobe of liver"; "Visium" matches "Visium Spatial Gene Expression V1").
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
    h5ad_url: str | None = None,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
    metadata: DatasetMetadata | None = None,
    source: str = "cellxgene_curation_api",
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

    # Use live metadata's exact filesize and H5AD asset URL automatically when supplied.
    resolved_expected_bytes = (
        expected_bytes
        if expected_bytes is not None
        else (metadata.file_size_bytes if metadata is not None else None)
    )
    resolved_h5ad_url = (
        h5ad_url
        if h5ad_url is not None
        else (metadata.h5ad_url if metadata is not None else None)
    )

    # Fast path: reuse an existing Bronze file only if it passes integrity checks.
    # Refuse to silently overwrite an unverified file to protect immutable raw data.
    if target.exists() and not force:
        ok, reason = verify_existing_bronze_file(
            target,
            manifest_path=manifest_file,
            expected_dataset_id=dataset_id,
            expected_bytes=resolved_expected_bytes,
            expected_sha256=expected_sha256,
        )
        if ok:
            existing = (
                load_bronze_manifest(manifest_file) if manifest_file.is_file() else None
            )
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
                metadata_verified=metadata is not None
                or (existing.metadata_verified if existing else False),
                reused_existing=True,
                metadata=asdict(metadata)
                if metadata
                else (existing.metadata if existing else {}),
            )
        raise ValueError(
            f"Existing Bronze file {target} could not be verified ({reason}); "
            "refusing to overwrite raw data silently. Pass force=True to replace."
        )

    # Download path: write into a sibling .part file so interrupted transfers never
    # masquerade as valid Bronze H5AD files at the final path.
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.part")

    if downloader is not None:
        download_fn = downloader
    else:
        download_fn = lambda did, dest: _stream_cellxgene_h5ad(
            did,
            dest,
            h5ad_url=resolved_h5ad_url,
        )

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
        if (
            resolved_expected_bytes is not None
            and byte_count != resolved_expected_bytes
        ):
            raise ValueError(
                f"Downloaded byte count mismatch: expected {resolved_expected_bytes}, "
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


def fetch_live_dataset_metadata(
    dataset_id: str,
    *,
    collection_id: str | None = None,
    api_base_url: str = CELLXGENE_CURATION_API_BASE,
    timeout_seconds: float = 30.0,
    http_get_json: Callable[[str, float], Any] | None = None,
) -> DatasetMetadata:
    """Query the public CZ CELLxGENE Curation v1 REST API for ``dataset_id``.

    Uses fast collection-scoped lookup when ``collection_id`` is provided,
    falling back to the global ``/datasets`` index otherwise. Requires only
    Python's standard library (zero ``cellxgene-census`` / ``s3fs`` dependencies).
    """
    if not dataset_id or not dataset_id.strip():
        raise ValueError("dataset_id must be a non-empty string")

    get_json = http_get_json if http_get_json is not None else _default_http_get_json
    base = api_base_url.rstrip("/")

    dataset_record: dict[str, Any] | None = None
    collection_name_fallback: str | None = None

    # Fast path (~0.5s): inspect only the parent collection when collection_id is known.
    if collection_id and collection_id.strip():
        col_payload = get_json(f"{base}/collections/{collection_id.strip()}", timeout_seconds)
        if isinstance(col_payload, dict):
            collection_name_fallback = (
                str(col_payload["name"]) if col_payload.get("name") else None
            )
            matches = [
                item
                for item in col_payload.get("datasets", [])
                if isinstance(item, dict)
                and (
                    item.get("dataset_id") == dataset_id
                    or item.get("dataset_version_id") == dataset_id
                )
            ]
            if len(matches) > 1:
                raise ValueError(
                    f"Expected one dataset record for {dataset_id!r} in collection "
                    f"{collection_id!r}, got {len(matches)}"
                )
            if len(matches) == 1:
                dataset_record = matches[0]

    # Fallback path: scan the global Curation v1 datasets listing.
    if dataset_record is None:
        all_datasets = get_json(f"{base}/datasets", timeout_seconds)
        if not isinstance(all_datasets, list):
            raise ValueError("Expected a JSON list from CELLxGENE /datasets endpoint")
        matches = [
            item
            for item in all_datasets
            if isinstance(item, dict)
            and (
                item.get("dataset_id") == dataset_id
                or item.get("dataset_version_id") == dataset_id
            )
        ]
        if not matches:
            raise LookupError(
                f"CELLxGENE dataset not found via Curation API: {dataset_id}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Expected one dataset record for {dataset_id!r}, got {len(matches)}"
            )
        dataset_record = matches[0]

    return _parse_curation_dataset_record(
        dataset_record,
        collection_id_fallback=collection_id,
        collection_name_fallback=collection_name_fallback,
    )


def _parse_curation_dataset_record(
    record: dict[str, Any],
    *,
    collection_id_fallback: str | None = None,
    collection_name_fallback: str | None = None,
) -> DatasetMetadata:
    """Convert a raw Curation v1 dataset JSON object into :class:`DatasetMetadata`."""
    h5ad_url: str | None = None
    file_size_bytes: int | None = None
    for asset in record.get("assets", []) or []:
        if isinstance(asset, dict) and str(asset.get("filetype", "")).upper() == "H5AD":
            if asset.get("url"):
                h5ad_url = str(asset["url"])
            if asset.get("filesize") is not None:
                file_size_bytes = int(asset["filesize"])
            break

    cell_count_raw = record.get("cell_count", record.get("total_cell_count"))
    license_raw = record.get("license")
    if isinstance(license_raw, dict):
        license_val = str(license_raw.get("label") or license_raw.get("name") or "") or None
    elif license_raw:
        license_val = str(license_raw)
    else:
        license_val = None

    return DatasetMetadata(
        dataset_id=str(record["dataset_id"]),
        organism=_join_ontology_labels(record.get("organism")),
        tissue=_join_ontology_labels(record.get("tissue")),
        assay=_join_ontology_labels(record.get("assay")),
        license=license_val,
        collection_id=(
            str(record["collection_id"])
            if record.get("collection_id")
            else collection_id_fallback
        ),
        collection_name=(
            str(record["collection_name"])
            if record.get("collection_name")
            else collection_name_fallback
        ),
        dataset_title=(
            str(record.get("title") or record.get("dataset_title"))
            if (record.get("title") or record.get("dataset_title"))
            else None
        ),
        dataset_version=(
            str(record["dataset_version_id"])
            if record.get("dataset_version_id")
            else None
        ),
        file_size_bytes=file_size_bytes,
        h5ad_url=h5ad_url,
        total_cell_count=int(cell_count_raw) if cell_count_raw is not None else None,
    )


def _join_ontology_labels(entries: Any) -> str | None:
    """Join ``[{'label': ...}, ...]`` ontology term lists into a clean string."""
    if isinstance(entries, str):
        return entries.strip() or None
    if not isinstance(entries, list):
        return None
    labels = [
        str(item["label"]).strip()
        for item in entries
        if isinstance(item, dict) and item.get("label")
    ]
    return "; ".join(labels) if labels else None


def _default_http_get_json(url: str, timeout_seconds: float) -> Any:
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "spatialcell-lakehouse/0.1",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
        return json.loads(response.read().decode("utf-8"))


def _stream_cellxgene_h5ad(
    dataset_id: str,
    dest_path: Path,
    *,
    h5ad_url: str | None = None,
    timeout_seconds: float = 120.0,
) -> None:
    """Stream the public H5AD asset URL to ``dest_path`` in bounded-memory chunks."""
    resolved_url = h5ad_url
    if not resolved_url:
        meta = fetch_live_dataset_metadata(dataset_id)
        resolved_url = meta.h5ad_url
    if not resolved_url:
        raise ValueError(
            f"No public H5AD asset URL found for CELLxGENE dataset {dataset_id!r}"
        )

    request = urllib.request.Request(
        resolved_url,
        headers={"User-Agent": "spatialcell-lakehouse/0.1"},
    )
    with (
        urllib.request.urlopen(request, timeout=timeout_seconds) as response,
        dest_path.open("wb") as out_handle,
    ):
        shutil.copyfileobj(response, out_handle, length=DEFAULT_DOWNLOAD_CHUNK_SIZE)
