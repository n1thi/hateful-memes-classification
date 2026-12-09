"""Rebuild a local dataset database while preserving the original."""

import argparse
from contextlib import closing
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory

from sqlalchemy.exc import SQLAlchemyError

from src.config import DATABASE_PATH, RAW_DATA_DIR
from src.data.manifest import manifest_path, sha256_file
from src.database.ingestion import ingest, publish_manifest
from src.database.schema import SCHEMA_VERSION

TABLE_KEYS = {
    "images": "image_path",
    "memes": "meme_id",
    "dataset_splits": "meme_id, split",
}
EXPECTED_INDEXES = {"ix_memes_image_path", "ix_dataset_splits_split"}


def _inspect(connection: sqlite3.Connection, allowed_versions: set[int]) -> None:
    objects = connection.execute(
        "SELECT type, name FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%'"
    ).fetchall()
    expected = {("table", name) for name in TABLE_KEYS} | {
        ("index", name) for name in EXPECTED_INDEXES
    }
    if set(objects) != expected:
        raise RuntimeError("Unexpected schema objects or missing dataset objects; rebuild stopped")
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version not in allowed_versions:
        raise RuntimeError(f"Unexpected database schema version: {version}")
    if connection.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
        raise RuntimeError("SQLite integrity check failed")
    if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise RuntimeError("SQLite foreign key check failed")


def _compare(original: sqlite3.Connection, candidate: sqlite3.Connection) -> None:
    for table, order in TABLE_KEYS.items():
        query = f"SELECT * FROM {table} ORDER BY {order}"
        before = original.execute(query)
        after = candidate.execute(query)
        if before.description != after.description:
            raise RuntimeError(f"Columns differ in {table}; rebuild stopped")
        for old, new in zip_longest(before, after):
            if old != new:
                raise RuntimeError(f"Existing records differ from the dataset in {table}; rebuild stopped")


def rebuild(raw_dir: Path = RAW_DATA_DIR, database: Path = DATABASE_PATH) -> Path:
    """Replace an offline database only if all stored dataset rows match."""
    database = database.absolute()
    if database.is_symlink() or not database.is_file():
        raise ValueError("Rebuild requires an existing regular database file")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as original:
        _inspect(original, {0, SCHEMA_VERSION})

    with TemporaryDirectory(prefix=".rebuild-", dir=database.parent) as temporary:
        candidate = ingest(raw_dir, Path(temporary) / database.name)
        with (
            closing(sqlite3.connect(database.as_uri() + "?mode=rw", uri=True)) as original,
            closing(sqlite3.connect(candidate.as_uri() + "?mode=ro", uri=True)) as updated,
        ):
            original.execute("BEGIN IMMEDIATE")
            if original.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
                raise RuntimeError("Rebuild requires an offline database in DELETE journal mode")
            original_stat = database.stat()
            identity = (original_stat.st_dev, original_stat.st_ino, original_stat.st_mtime_ns)
            _inspect(original, {0, SCHEMA_VERSION})
            _inspect(updated, {SCHEMA_VERSION})
            _compare(original, updated)

            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup = database.with_name(f"{database.stem}.backup-{stamp}.db")
            staged_backup = Path(temporary) / backup.name
            shutil.copy2(database, staged_backup)
            if sha256_file(staged_backup) != sha256_file(database):
                raise RuntimeError("Backup verification failed")
            backup.hardlink_to(staged_backup)

            provenance = manifest_path(candidate)
            publish_manifest(provenance, database.parent / "manifests" / provenance.name)
            current = database.stat()
            if (current.st_dev, current.st_ino, current.st_mtime_ns) != identity:
                raise RuntimeError("Active database changed during rebuild")
            candidate.replace(database)
    print(f"Active database rebuilt: {database}")
    print(f"Original database backup: {backup}")
    return backup


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild the offline dataset database with a backup.")
    parser.add_argument("--replace", required=True, action="store_true", help="Replace after full parity checks.")
    parser.parse_args()
    try:
        rebuild()
    except (OSError, ValueError, RuntimeError, sqlite3.Error, SQLAlchemyError) as exc:
        print(f"Rebuild failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
