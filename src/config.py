"""Project paths and dataset constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
IMAGE_DIR = RAW_DATA_DIR / "img"
DATABASE_PATH = PROJECT_ROOT / "data" / "hateful_memes.db"

REQUIRED_COLUMNS = ("id", "img", "text", "label")
SPLITS = ("train", "dev_seen", "dev_unseen", "test_seen", "test_unseen")

DATASET_SOURCE = "cs5242-hateful-memes/hateful-memes-data"
