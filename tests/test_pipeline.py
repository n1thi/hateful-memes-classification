"""Pipeline tests using generated annotations and images."""

import contextlib
from contextlib import closing
from dataclasses import asdict
from hashlib import sha1
import io
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from src.config import SPLITS
from src.data.loader import load_metadata
from src.data.manifest import manifest_path, sha256_file
from src.data.validator import validate_images, validate_metadata
from src.database.connection import create_sqlite_engine
from src.database.ingestion import ingest
from src.database.rebuild import rebuild
from src.database.repository import ClassifierRepository, GroundTruthRepository
from src.database.schema import SCHEMA_VERSION


class PipelineTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.image_dir = self.root / "img"
        self.image_dir.mkdir()
        self.database = self.root / "output.db"
        self.rows = {
            split: [dict(id=f"{i:05d}", img=f"img/{i:05d}.png", text="  Sample café!  ", label=0)]
            for i, split in enumerate(SPLITS, start=1)
        }
        self.rows["dev_unseen"] = [dict(self.rows["dev_seen"][0], label=1)]
        self.write_metadata()
        Image.new("RGB", (3, 2)).save(self.image_dir / "00001.png")
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def write_metadata(self):
        for split, rows in self.rows.items():
            (self.root / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )

    def test_metadata_rejects_invalid_values(self):
        for updates, error in (
            ({"id": True}, "invalid IDs"),
            ({"id": 1.0}, "invalid IDs"),
            ({"label": "1"}, "invalid labels"),
            ({"text": "  "}, "captions"),
            ({"text": None}, "missing values"),
            ({"img": "img/../escape.png"}, "invalid image paths"),
            ({"img": "/img/1.png"}, "invalid image paths"),
        ):
            with self.subTest(updates=updates):
                records = load_metadata(self.root)
                for key, value in updates.items():
                    records.at[0, key] = value
                with self.assertRaisesRegex(ValueError, error):
                    validate_metadata(records)

    def test_metadata_rejects_inconsistent_or_overlapping_records(self):
        cases = (
            ("dev_unseen", {"text": "different"}, "inconsistent"),
            ("test_seen", {"img": self.rows["train"][0]["img"]}, "overlap"),
            ("test_seen", {**self.rows["train"][0]}, "overlap"),
        )
        for split, updates, error in cases:
            with self.subTest(split=split, updates=updates):
                records = load_metadata(self.root)
                index = records.index[records["split"].eq(split)][0]
                for key, value in updates.items():
                    records.at[index, key] = int(value) if key == "id" else value
                with self.assertRaisesRegex(ValueError, error):
                    validate_metadata(records)

        self.rows["train"].append(dict(self.rows["train"][0], id=1))
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "Duplicate id"):
            validate_metadata(load_metadata(self.root))

    def test_loader_errors_include_source_file(self):
        path = self.root / "train.jsonl"
        path.write_text('{"id": 1}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "train.jsonl:1: missing columns"):
            load_metadata(self.root)
        path.write_text("{\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "train.jsonl:1: invalid JSON"):
            load_metadata(self.root)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Cannot read metadata file.*train.jsonl"):
            load_metadata(self.root)

    def test_image_validation_reports_duplicates_and_invalid_files(self):
        png = self.image_dir / "00001.png"
        (self.image_dir / "00002.png").write_bytes(png.read_bytes())
        (self.image_dir / "00004.png").touch()
        (self.image_dir / "00005.png").write_bytes(b"invalid synthetic PNG")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            images = validate_images(load_metadata(self.root), self.image_dir)
        self.assertEqual(len(images), 4)
        self.assertEqual(int(images["is_available"].sum()), 4)
        self.assertEqual(int(images["is_valid"].sum()), 2)
        self.assertIn("1 empty, 1 corrupted, 1 duplicate hashes", output.getvalue())
        self.assertIn("train / dev_seen: 1", output.getvalue())

    def test_ingestion_preserves_text_labels_and_missing_images(self):
        self.assertEqual(ingest(self.root, self.database), self.database)
        engine = create_sqlite_engine(self.database)
        self.addCleanup(engine.dispose)
        with engine.connect() as connection:
            self.assertEqual(connection.execute(text("PRAGMA integrity_check")).scalar(), "ok")
            self.assertEqual(connection.execute(text("PRAGMA foreign_key_check")).all(), [])
            self.assertEqual(connection.execute(text("SELECT count(*) FROM memes")).scalar(), 4)
            self.assertEqual(connection.execute(text("SELECT count(*) FROM dataset_splits")).scalar(), 5)
            self.assertEqual(
                connection.execute(text(
                    "SELECT original_text, char_count, word_count FROM memes WHERE meme_id=1"
                )).one(),
                ("  Sample café!  ", len("  Sample café!  "), 2),
            )
            self.assertEqual(
                connection.execute(text(
                    "SELECT label FROM dataset_splits WHERE meme_id=2 ORDER BY split"
                )).scalars().all(), [0, 1],
            )
            self.assertEqual(
                connection.execute(text(
                    "SELECT is_available, is_valid, width, sha256 FROM images "
                    "WHERE image_path='img/00002.png'"
                )).one(), (0, 0, None, None),
            )
        original = self.database.read_bytes()
        with self.assertRaisesRegex(FileExistsError, "already exists"):
            ingest(self.root, self.database)
        self.assertEqual(self.database.read_bytes(), original)

    def test_database_constraints(self):
        ingest(self.root, self.database)
        engine = create_sqlite_engine(self.database)
        self.addCleanup(engine.dispose)
        statements = (
            "INSERT INTO dataset_splits VALUES (999, 'train', 0)",
            "INSERT INTO dataset_splits VALUES (1, 'train', 0)",
            "INSERT INTO dataset_splits VALUES (1, 'unknown', 0)",
            "INSERT INTO dataset_splits VALUES (1, 'dev_seen', 2)",
            "UPDATE memes SET char_count=-1 WHERE meme_id=1",
            "UPDATE images SET width=0 WHERE is_valid=1",
            "UPDATE images SET file_size_kb=-1 WHERE is_available=1",
            "UPDATE images SET is_available=0 WHERE is_valid=1",
        )
        for statement in statements:
            with self.subTest(statement=statement):
                with self.assertRaises(IntegrityError), engine.begin() as connection:
                    connection.execute(text(statement))

    def test_failed_verification_does_not_publish(self):
        with patch("src.database.ingestion._verify_database", side_effect=RuntimeError("test failure")):
            with self.assertRaisesRegex(RuntimeError, "test failure"):
                ingest(self.root, self.database)
        self.assertFalse(self.database.exists())
        self.assertEqual(list(self.root.glob(".ingestion-*")), [])

    def test_hardened_storage_constraints(self):
        ingest(self.root, self.database)
        engine = create_sqlite_engine(self.database)
        self.addCleanup(engine.dispose)
        with engine.connect() as connection:
            self.assertEqual(connection.exec_driver_sql("PRAGMA user_version").scalar(), SCHEMA_VERSION)
        statements = (
            "UPDATE images SET width='bad' WHERE is_valid=1",
            "UPDATE images SET height=1.25 WHERE is_valid=1",
            "UPDATE images SET aspect_ratio='bad' WHERE is_valid=1",
            "UPDATE images SET file_size_kb=1e999 WHERE is_valid=1",
            "UPDATE images SET sha256='abc' WHERE is_valid=1",
            "UPDATE images SET sha256=printf('%064s', 'z') WHERE is_valid=1",
            "UPDATE images SET sha256=CAST(sha256 AS BLOB) WHERE is_valid=1",
            "UPDATE images SET sha256=NULL WHERE is_valid=1",
            "UPDATE images SET width=2 WHERE is_available=0",
            "UPDATE images SET is_valid=1 WHERE is_available=0",
            "UPDATE images SET is_available=2 WHERE is_valid=1",
            "UPDATE memes SET char_count='bad'",
            "UPDATE memes SET word_count=2.5",
            "INSERT INTO memes VALUES ('bad', 'img/00001.png', 'synthetic', 9, 1)",
            "UPDATE dataset_splits SET label=0.25",
            "UPDATE dataset_splits SET meme_id='bad'",
        )
        for statement in statements:
            with self.subTest(statement=statement):
                with self.assertRaises(IntegrityError), engine.begin() as connection:
                    connection.exec_driver_sql(statement)

    def test_ingestion_requires_usable_images(self):
        image = self.image_dir / "00001.png"
        image.unlink()
        self.image_dir.rmdir()
        with self.assertRaisesRegex(ValueError, "Image directory is missing"):
            ingest(self.root, self.database)
        self.image_dir.mkdir()
        image.write_bytes(b"corrupt fixture")
        with self.assertRaisesRegex(ValueError, "No usable dataset images"):
            ingest(self.root, self.database)
        self.assertFalse(self.database.exists())

    def test_manifest_binds_database_and_source_contents(self):
        ingest(self.root, self.database)
        first = json.loads(manifest_path(self.database).read_text())
        self.assertEqual(first["database_sha256"], sha256_file(self.database))
        self.assertIsNone(first["source"]["revision"])
        self.assertIsNone(first["expected_for_audited_revision"])
        self.assertEqual(first["schema_version"], SCHEMA_VERSION)
        self.assertEqual(first["actual"]["tables"], {"images": 4, "memes": 4, "dataset_splits": 5})
        self.assertEqual(first["actual"]["split_coverage"]["train"], {
            "records": 1, "available": 1, "valid": 1,
        })
        self.assertEqual(first["actual"]["images"]["missing"], 3)
        self.assertEqual(first["actual"]["images"]["empty"], 0)
        self.assertEqual(first["source"]["jsonl_sha256"]["train.jsonl"],
                         sha256_file(self.root / "train.jsonl"))

        replay = ingest(self.root, self.root / "replay.db")
        self.assertEqual(json.loads(manifest_path(replay).read_text())["snapshot_id"], first["snapshot_id"])
        Image.new("RGB", (3, 2), "red").save(self.image_dir / "00001.png")
        changed = ingest(self.root, self.root / "changed.db")
        self.assertNotEqual(
            json.loads(manifest_path(changed).read_text())["snapshot_id"], first["snapshot_id"]
        )

    def test_classifier_retrieval_and_authorized_ground_truth(self):
        Image.new("RGB", (4, 3)).save(self.image_dir / "00002.png")
        (self.image_dir / "00004.png").write_bytes(b"corrupted")
        self.rows["train"].append(dict(id=6, img="img/00006.png", text="Another caption", label=1))
        self.write_metadata()
        ingest(self.root, self.database)
        classifier = ClassifierRepository(
            allowed_splits=("train", "dev_seen", "dev_unseen", "test_seen"), database=self.database
        )
        labels = GroundTruthRepository(allowed_splits=("dev_unseen",), database=self.database)
        self.addCleanup(classifier.close)
        self.addCleanup(labels.close)
        first, = classifier.list_memes(split="train", limit=1)
        self.assertEqual(first.meme_id, 1)
        self.assertEqual(first.original_text, "  Sample café!  ")
        self.assertEqual(first.image_path, "img/00001.png")
        self.assertNotIn("label", asdict(first))
        self.assertEqual(classifier.list_memes(split="train", after_id=1)[0].meme_id, 6)
        self.assertEqual(classifier.list_memes(split="train", require_valid=True), [first])
        self.assertIsNone(classifier.get_meme(6, split="train", require_available=True))
        self.assertEqual(len(classifier.list_memes(split="test_seen", require_available=True)), 1)
        self.assertEqual(classifier.list_memes(split="test_seen", require_valid=True), [])
        self.assertEqual(classifier.get_meme(2, split="dev_unseen").split, "dev_unseen")
        self.assertEqual(labels.list_labels(split="dev_unseen")[0].label, 1)
        with self.assertRaises(PermissionError):
            classifier.list_memes(split="test_unseen")
        with self.assertRaises(PermissionError):
            labels.list_labels(split="dev_seen")
        with self.assertRaises(ValueError):
            classifier.list_memes(split="train", limit=1001)

    def test_concurrent_output_is_not_overwritten(self):
        original_link = Path.hardlink_to

        def race(destination, source):
            if destination == self.database:
                destination.write_bytes(b"competing publisher")
            return original_link(destination, source)

        with patch.object(Path, "hardlink_to", autospec=True, side_effect=race):
            with self.assertRaisesRegex(FileExistsError, "already exists"):
                ingest(self.root, self.database)
        self.assertEqual(self.database.read_bytes(), b"competing publisher")
        self.assertFalse(manifest_path(self.database).exists())

    def test_rebuild_refuses_extra_data_and_preserves_original_on_failure(self):
        ingest(self.root, self.database)
        with closing(sqlite3.connect(self.database)) as connection:
            connection.execute("CREATE TABLE user_data (id INTEGER)")
            connection.execute("INSERT INTO user_data VALUES (1)")
            connection.commit()
        before = self.database.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "Unexpected schema"):
            rebuild(self.root, self.database)
        self.assertEqual(self.database.read_bytes(), before)

        with closing(sqlite3.connect(self.database)) as connection:
            connection.execute("DROP TABLE user_data")
            connection.commit()
        before = self.database.read_bytes()
        self.rows["train"][0]["text"] = "Changed fixture"
        self.write_metadata()
        with self.assertRaisesRegex(RuntimeError, "Existing records differ"):
            rebuild(self.root, self.database)
        self.assertEqual(self.database.read_bytes(), before)

    def test_rebuild_preserves_backup_and_recovers_from_publication_failure(self):
        ingest(self.root, self.database)
        with closing(sqlite3.connect(self.database)) as connection:
            connection.execute("PRAGMA user_version = 0")
        before = self.database.read_bytes()
        with patch.object(Path, "replace", side_effect=OSError("synthetic publication failure")):
            with self.assertRaisesRegex(OSError, "publication failure"):
                rebuild(self.root, self.database)
        self.assertEqual(self.database.read_bytes(), before)
        backup = rebuild(self.root, self.database)
        self.assertEqual(backup.read_bytes(), before)
        with closing(sqlite3.connect(self.database)) as connection:
            self.assertEqual(connection.execute("PRAGMA user_version").fetchone(), (SCHEMA_VERSION,))
            self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone(), ("ok",))
        self.assertTrue(manifest_path(self.database).is_file())

    def test_manifest_verifies_revision_against_local_tree(self):
        cache = self.root / ".cache" / "huggingface"
        (cache / "trees").mkdir(parents=True)
        (cache / "download").mkdir()
        revision = "a" * 40
        files = {}
        for split in SPLITS:
            name = f"{split}.jsonl"
            content = (self.root / name).read_bytes()
            files[name] = {
                "blob_id": sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
            }
            (cache / "download" / f"{name}.metadata").write_text(revision + "\n")
        files["img/00001.png"] = {"lfs_sha256": sha256_file(self.image_dir / "00001.png")}
        (cache / "trees" / f"{revision}.json").write_text(json.dumps({"files": files}))
        ingest(self.root, self.database)
        manifest = json.loads(manifest_path(self.database).read_text())
        self.assertEqual(manifest["source"]["revision"], revision)

        Image.new("RGB", (4, 2)).save(self.image_dir / "00001.png")
        modified = ingest(self.root, self.root / "modified.db")
        manifest = json.loads(manifest_path(modified).read_text())
        self.assertIsNone(manifest["source"]["revision"])
