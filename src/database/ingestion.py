"""Build and verify the SQLite dataset with python -m src.database.ingestion."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import pandas as pd
from sqlalchemy import Integer, cast, func, insert, select, text
from sqlalchemy.engine import Connection
from sqlalchemy.exc import SQLAlchemyError

from src.config import DATABASE_PATH, RAW_DATA_DIR
from src.data.loader import load_metadata
from src.data.manifest import annotation_checksums, build_manifest
from src.data.preprocessor import prepare_tables
from src.data.validator import validate_images, validate_metadata
from src.database.connection import create_sqlite_engine
from src.database.schema import SCHEMA_VERSION, dataset_splits, images, memes, metadata


def _verify_database(
    connection: Connection,
    tables: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> dict[str, dict[str, int]]:
    for table, frame in zip((images, memes, dataset_splits), tables, strict=True):
        count = connection.scalar(select(func.count()).select_from(table))
        if count != len(frame):
            raise RuntimeError(f"{table.name}: expected {len(frame):,} rows, found {count:,}")
        print(f"  {table.name}: {count:,} rows")

    integrity = connection.execute(text("PRAGMA integrity_check")).scalars().all()
    violations = connection.execute(text("PRAGMA foreign_key_check")).all()
    if integrity != ["ok"] or violations:
        raise RuntimeError(
            f"Database checks failed: integrity={integrity}, foreign key violations={len(violations)}"
        )
    print("  SQLite integrity check: ok")
    print("  Foreign key violations: 0")

    split_query = (
        select(
            dataset_splits.c.split, func.count(),
            func.sum(cast(images.c.is_available, Integer)),
            func.sum(cast(images.c.is_valid, Integer)),
        )
        .select_from(dataset_splits.join(memes).join(images))
        .group_by(dataset_splits.c.split)
        .order_by(dataset_splits.c.split)
    )
    expected = (
        tables[2].merge(tables[1][["meme_id", "image_path"]], on="meme_id")
        .merge(tables[0][["image_path", "is_available", "is_valid"]], on="image_path")
        .groupby("split")
        .agg(records=("meme_id", "size"), available=("is_available", "sum"), valid=("is_valid", "sum"))
    )
    counts = connection.execute(split_query).all()
    expected_counts = list(expected.itertuples())
    if counts != expected_counts:
        raise RuntimeError("Database split counts or image coverage differ from prepared data")

    print("  Split                 Records    Available    Valid")
    for split, records, available, valid in counts:
        print(f"  {split:<20} {records:>7,} {available:>12,} {valid:>8,}")
    print(f"  Records with valid images: {sum(row[3] for row in counts):,}")
    return {
        split: {"records": records, "available": available, "valid": valid}
        for split, records, available, valid in counts
    }


def ingest(raw_dir: Path = RAW_DATA_DIR, database_path: Path = DATABASE_PATH) -> Path:
    """Validate, insert, and publish a new database without replacing an existing file."""
    database_path = database_path.absolute()
    exists_message = f"Database already exists at {database_path}. Choose a new destination or move it."
    if database_path.exists() or database_path.is_symlink():
        raise FileExistsError(exists_message)

    image_dir = raw_dir / "img"
    if not image_dir.is_dir():
        raise ValueError(f"Image directory is missing: {image_dir}")
    checksums = annotation_checksums(raw_dir)
    records = load_metadata(raw_dir)
    validate_metadata(records)
    image_records = validate_images(records, image_dir)
    if not image_records["is_valid"].any():
        raise ValueError(f"No usable dataset images in {image_dir}")
    if checksums != annotation_checksums(raw_dir):
        raise RuntimeError("Source annotations changed during ingestion")
    tables = prepare_tables(records, image_records)

    database_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ingestion-", dir=database_path.parent) as staging_dir:
        staged_path = Path(staging_dir) / database_path.name
        engine = create_sqlite_engine(staged_path)
        try:
            with engine.begin() as connection:
                metadata.create_all(connection)
                connection.exec_driver_sql(f"PRAGMA user_version = {SCHEMA_VERSION}")
                for table, frame in zip((images, memes, dataset_splits), tables, strict=True):
                    rows = frame.astype(object).where(frame.notna(), None).to_dict("records")
                    connection.execute(insert(table), rows)
                print("Database validation:")
                coverage = _verify_database(connection, tables)
        finally:
            engine.dispose()

        manifest = build_manifest(raw_dir, staged_path, checksums, tables, coverage)
        staged_manifest = Path(staging_dir) / "manifest.json"
        staged_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        manifest_file = (
            database_path.parent / "manifests" / f"{manifest['database_sha256']}.json"
        )

        # Publish the manifest first. Its filename binds it to one database
        # digest, even if publication fails or another process wins the race.
        publish_manifest(staged_manifest, manifest_file)

        # A hard link publishes the completed file atomically and fails if
        # another process has already created the destination.
        try:
            database_path.hardlink_to(staged_path)
        except FileExistsError as exc:
            raise FileExistsError(exists_message) from exc
    print(f"Database created: {database_path}")
    print(f"Dataset manifest: {manifest_file}")
    return database_path


def publish_manifest(staged_manifest: Path, destination: Path) -> None:
    """Publish provenance using a no-overwrite hard link."""
    destination.parent.mkdir(exist_ok=True)
    try:
        destination.hardlink_to(staged_manifest)
    except FileExistsError:
        old = json.loads(destination.read_text(encoding="utf-8"))
        new = json.loads(staged_manifest.read_text(encoding="utf-8"))
        if any(old.get(key) != new[key] for key in ("database_sha256", "snapshot_id")):
            raise RuntimeError("Existing manifest conflicts with verified database provenance")


def main() -> int:
    """Run ingestion and return a shell-friendly exit status."""
    try:
        ingest()
    except (OSError, ValueError, RuntimeError, SQLAlchemyError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
