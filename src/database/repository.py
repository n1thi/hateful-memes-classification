"""Bounded, split-scoped classifier inputs and separate ground-truth access."""

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select

from src.config import DATABASE_PATH, SPLITS
from src.database.connection import create_sqlite_engine
from src.database.schema import dataset_splits, images, memes

MAX_BATCH_SIZE = 1000


@dataclass(frozen=True)
class MemeInput:
    """Structured classifier input with no annotation label."""

    meme_id: int
    split: str
    original_text: str
    image_path: str
    width: int | None
    height: int | None
    aspect_ratio: float | None
    file_size_kb: float | None
    format: str | None
    color_mode: str | None
    sha256: str | None
    is_available: bool
    is_valid: bool


@dataclass(frozen=True)
class GroundTruth:
    meme_id: int
    split: str
    label: int


def _page_args(limit: int, after_id: int | None) -> None:
    if type(limit) is not int or not 1 <= limit <= MAX_BATCH_SIZE:
        raise ValueError(f"limit must be between 1 and {MAX_BATCH_SIZE}")
    if after_id is not None and (type(after_id) is not int or not 0 <= after_id < 2**63):
        raise ValueError("after_id must be a nonnegative SQLite integer")


class _SplitRepository:
    def __init__(self, *, allowed_splits: Collection[str], database: Path = DATABASE_PATH):
        self._allowed_splits = frozenset(allowed_splits)
        if not self._allowed_splits or not self._allowed_splits.issubset(SPLITS):
            raise ValueError("Provide a nonempty allowlist of supported splits")
        self._engine = create_sqlite_engine(database, read_only=True)

    def _require_split(self, split: str) -> None:
        if split not in self._allowed_splits:
            raise PermissionError(f"Split is outside the configured allowlist: {split}")

    def close(self) -> None:
        self._engine.dispose()


class ClassifierRepository(_SplitRepository):
    """Expose only label-free records from caller-authorized splits."""

    def _query(self, split: str, require_available: bool, require_valid: bool):
        self._require_split(split)
        query = (
            select(memes.c.meme_id, dataset_splits.c.split, memes.c.original_text, *images.c)
            .select_from(dataset_splits.join(memes).join(images))
            .where(dataset_splits.c.split == split)
        )
        if require_available or require_valid:
            query = query.where(images.c.is_available.is_(True))
        if require_valid:
            query = query.where(images.c.is_valid.is_(True))
        return query

    def get_meme(
        self, meme_id: int, *, split: str,
        require_available: bool = False, require_valid: bool = False,
    ) -> MemeInput | None:
        if type(meme_id) is not int or not 0 <= meme_id < 2**63:
            raise ValueError("meme_id must be a nonnegative SQLite integer")
        query = self._query(split, require_available, require_valid)
        with self._engine.connect() as connection:
            row = connection.execute(query.where(memes.c.meme_id == meme_id)).mappings().one_or_none()
            return MemeInput(**row) if row is not None else None

    def list_memes(
        self, *, split: str, limit: int = 100, after_id: int | None = None,
        require_available: bool = False, require_valid: bool = False,
    ) -> list[MemeInput]:
        _page_args(limit, after_id)
        query = self._query(split, require_available, require_valid)
        if after_id is not None:
            query = query.where(dataset_splits.c.meme_id > after_id)
        query = query.order_by(dataset_splits.c.meme_id).limit(limit)
        with self._engine.connect() as connection:
            return [MemeInput(**row) for row in connection.execute(query).mappings()]


class GroundTruthRepository(_SplitRepository):
    """Use solely in authorized training and evaluation code."""

    def list_labels(
        self, *, split: str, limit: int = 100, after_id: int | None = None,
    ) -> list[GroundTruth]:
        self._require_split(split)
        _page_args(limit, after_id)
        query = select(dataset_splits).where(dataset_splits.c.split == split)
        if after_id is not None:
            query = query.where(dataset_splits.c.meme_id > after_id)
        query = query.order_by(dataset_splits.c.meme_id).limit(limit)
        with self._engine.connect() as connection:
            return [GroundTruth(**row) for row in connection.execute(query).mappings()]
