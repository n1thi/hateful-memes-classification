"""Validate annotation records and inspect local image files."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
from numbers import Integral
from pathlib import Path, PurePosixPath

import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import IMAGE_DIR, REQUIRED_COLUMNS, SPLITS


def _is_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _is_image_path(value: object) -> bool:
    if not isinstance(value, str) or any(char in value for char in ("\\", "\x00", ":")):
        return False
    path = PurePosixPath(value)
    return (
        path.as_posix() == value
        and len(path.parts) >= 2
        and path.parts[0] == "img"
        and ".." not in path.parts
        and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )


def validate_metadata(records: pd.DataFrame) -> None:
    """Reject malformed or inconsistent annotations without logging captions."""
    required = [*REQUIRED_COLUMNS, "split"]
    if not set(required).issubset(records.columns):
        raise ValueError("Metadata is missing required columns")
    if records.empty or records[required].isna().any().any():
        raise ValueError("Metadata is empty or contains missing values")

    checks = {
        "invalid IDs": records["id"].map(
            lambda value: not (_is_integer(value) and 0 <= value < 2**63)
        ),
        "invalid labels": records["label"].map(
            lambda value: not (_is_integer(value) and value in (0, 1))
        ),
        "empty or invalid captions": records["text"].map(
            lambda value: not isinstance(value, str) or not value.strip()
        ),
        "invalid image paths": ~records["img"].map(_is_image_path),
        "unsupported splits": ~records["split"].isin(SPLITS),
    }
    problems = [f"{name} ({mask.sum()})" for name, mask in checks.items() if mask.any()]
    if problems:
        raise ValueError("Metadata validation failed: " + ", ".join(problems))

    for column in ("id", "img"):
        if records.duplicated(["split", column]).any():
            raise ValueError(f"Duplicate {column} within a split")

    variants = records.groupby("id")[["img", "text"]].nunique()
    if variants.gt(1).any().any():
        raise ValueError("Shared meme IDs have inconsistent image paths or captions")

    is_train = records["split"].eq("train")
    for column in ("id", "img"):
        overlap = set(records.loc[is_train, column]) & set(records.loc[~is_train, column])
        if overlap:
            raise ValueError(f"Training/evaluation {column} overlap ({len(overlap)})")

    print(f"Metadata validated: {len(records):,} records, {records['id'].nunique():,} meme IDs")


def _file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as image_file:
        for chunk in iter(lambda: image_file.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_image(image_path: str, image_dir: Path) -> tuple[dict, str]:
    relative_path = PurePosixPath(image_path).relative_to("img")
    path = image_dir / relative_path
    if not path.resolve().is_relative_to(image_dir):
        raise ValueError("An image path resolves outside the configured image directory")

    row = dict(
        image_path=image_path, width=None, height=None, aspect_ratio=None,
        file_size_kb=None, format=None, color_mode=None, sha256=None,
        is_available=False, is_valid=False,
    )
    if not path.is_file():
        return row, "missing"

    row["is_available"] = True
    size = path.stat().st_size
    row["file_size_kb"] = size / 1024
    row["sha256"] = _file_hash(path)
    if size == 0:
        return row, "empty"

    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            row.update(
                width=width, height=height, aspect_ratio=width / height,
                format=image.format, color_mode=image.mode, is_valid=True,
            )
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return row, "corrupted"
    return row, "valid"


def validate_images(records: pd.DataFrame, image_dir: Path = IMAGE_DIR) -> pd.DataFrame:
    """Inspect each referenced file once and report exact-content overlaps."""
    image_dir = image_dir.resolve()
    rows = []
    statuses: Counter[str] = Counter()
    for image_path in tqdm(sorted(records["img"].unique()), desc="Validating images", unit="image", mininterval=1.0):
        row, status = _inspect_image(image_path, image_dir)
        rows.append(row)
        statuses[status] += 1

    images = pd.DataFrame(rows)
    duplicate_files = images["sha256"].dropna().duplicated().sum()
    images.attrs["validation_counts"] = {
        status: statuses[status] for status in ("valid", "missing", "empty", "corrupted")
    }
    images.attrs["validation_counts"]["duplicate_hashes"] = int(duplicate_files)
    print(
        f"Images: {len(images):,} expected, {images['is_available'].sum():,} available, "
        f"{statuses['missing']:,} missing, {statuses['valid']:,} valid, "
        f"{statuses['empty']:,} empty, {statuses['corrupted']:,} corrupted, "
        f"{duplicate_files:,} duplicate hashes (additional files)"
    )

    memberships = records[["split", "img"]].merge(
        images[["image_path", "sha256"]], left_on="img", right_on="image_path"
    )
    hashes_by_split = {
        split: set(memberships.loc[memberships["split"].eq(split), "sha256"].dropna())
        for split in SPLITS
    }
    print("Shared SHA-256 hashes by split pair (includes shared paths):")
    for first, second in combinations(SPLITS, 2):
        print(f"  {first} / {second}: {len(hashes_by_split[first] & hashes_by_split[second]):,}")
    return images
