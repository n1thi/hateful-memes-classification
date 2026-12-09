"""Build a local, content-addressed record of a verified ingestion."""

from datetime import datetime, timezone
from hashlib import file_digest, sha1, sha256
import json
from pathlib import Path
import re

import pandas as pd

from src.config import DATASET_SOURCE, SPLITS
from src.database.schema import SCHEMA_VERSION

AUDITED_REVISION = "a3b0091dc58efd09d3661335fe0d764ceb839690"
AUDITED_COVERAGE = {
    "train": (8500, 8500), "dev_seen": (500, 500), "dev_unseen": (540, 400),
    "test_seen": (1000, 1000), "test_unseen": (2000, 0),
}


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def annotation_checksums(raw_dir: Path) -> dict[str, str]:
    return {f"{split}.jsonl": sha256_file(raw_dir / f"{split}.jsonl") for split in SPLITS}


def _fingerprint(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _verified_revision(
    raw_dir: Path, checksums: dict[str, str], inventory: dict[str, str | None]
) -> str | None:
    """Match local annotations and present image bytes to one cached Hub tree."""
    cache = raw_dir / ".cache" / "huggingface"
    try:
        revisions = {
            (cache / "download" / f"{name}.metadata").read_text().splitlines()[0]
            for name in checksums
        }
        if len(revisions) != 1:
            return None
        revision = revisions.pop()
        if not re.fullmatch(r"[a-f0-9]{40}", revision):
            return None
        tree = json.loads((cache / "trees" / f"{revision}.json").read_text())["files"]
        for name, expected_sha in checksums.items():
            content = (raw_dir / name).read_bytes()
            git_blob = sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            if sha256(content).hexdigest() != expected_sha or git_blob != tree[name]["blob_id"]:
                return None
        if any(
            tree[path].get("lfs_sha256") != digest
            for path, digest in inventory.items() if digest is not None
        ):
            return None
        return revision
    except (OSError, ValueError, IndexError, KeyError, AttributeError, TypeError):
        return None


def build_manifest(
    raw_dir: Path, database: Path, checksums: dict[str, str],
    tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], coverage: dict,
) -> dict:
    images, memes, memberships = tables
    available = int(images["is_available"].sum())
    inventory = {
        row.image_path: row.sha256 if pd.notna(row.sha256) else None
        for row in images[["image_path", "sha256"]].itertuples(index=False)
    }
    revision = _verified_revision(raw_dir, checksums, inventory)
    source = {"repository": DATASET_SOURCE, "revision": revision, "jsonl_sha256": checksums}
    inventory_hash = _fingerprint(inventory)
    expected = None
    if revision == AUDITED_REVISION:
        expected = {
            "tables": {"images": 12140, "memes": 12140, "dataset_splits": 12540},
            "images": {"available": 10000, "valid": 10000, "missing": 2140,
                       "empty": 0, "corrupted": 0, "duplicate_hashes": 0},
            "split_coverage": {
                split: {"records": total, "available": available, "valid": available}
                for split, (total, available) in AUDITED_COVERAGE.items()
            },
        }
    return {
        "snapshot_id": _fingerprint({"source": source, "image_inventory_sha256": inventory_hash}),
        "source": source,
        "image_inventory_sha256": inventory_hash,
        "schema_version": SCHEMA_VERSION,
        "database_sha256": sha256_file(database),
        "expected_for_audited_revision": expected,
        "actual": {
            "tables": {"images": len(images), "memes": len(memes), "dataset_splits": len(memberships)},
            "images": {"available": available, **images.attrs["validation_counts"]},
            "split_coverage": coverage,
        },
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def manifest_path(database: Path) -> Path:
    """Find the manifest for the exact published database bytes."""
    return database.parent / "manifests" / f"{sha256_file(database)}.json"
