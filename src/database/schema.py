"""SQLAlchemy Core definitions for the normalized dataset."""

from sqlalchemy import (
    Boolean, CheckConstraint, Column, Float, ForeignKey, Index, Integer,
    MetaData, String, Table, Text,
)

from src.config import SPLITS

SCHEMA_VERSION = 1
metadata = MetaData()

images = Table(
    "images", metadata,
    Column("image_path", Text, primary_key=True),
    Column("width", Integer),
    Column("height", Integer),
    Column("aspect_ratio", Float),
    Column("file_size_kb", Float),
    Column("format", String),
    Column("color_mode", String),
    Column("sha256", String(64)),
    Column("is_available", Boolean(create_constraint=True, name="available_boolean"), nullable=False),
    Column("is_valid", Boolean(create_constraint=True, name="valid_boolean"), nullable=False),
    CheckConstraint("typeof(width) = 'integer' AND width > 0 OR width IS NULL", name="positive_width"),
    CheckConstraint("typeof(height) = 'integer' AND height > 0 OR height IS NULL", name="positive_height"),
    CheckConstraint(
        "aspect_ratio IS NULL OR (typeof(aspect_ratio) IN ('integer', 'real') "
        "AND aspect_ratio > 0 AND aspect_ratio < 1e999)",
        name="positive_aspect_ratio",
    ),
    CheckConstraint(
        "file_size_kb IS NULL OR (typeof(file_size_kb) IN ('integer', 'real') "
        "AND file_size_kb >= 0 AND file_size_kb < 1e999)",
        name="nonnegative_file_size",
    ),
    CheckConstraint(
        "sha256 IS NULL OR (typeof(sha256) = 'text' AND length(sha256) = 64 "
        "AND length(CAST(sha256 AS BLOB)) = 64 AND sha256 NOT GLOB '*[^0-9a-fA-F]*')",
        name="sha256_hex",
    ),
    CheckConstraint(
        "is_available = 1 OR (width IS NULL AND height IS NULL AND aspect_ratio IS NULL "
        "AND file_size_kb IS NULL AND format IS NULL AND color_mode IS NULL AND sha256 IS NULL)",
        name="missing_image_has_no_metadata",
    ),
    CheckConstraint(
        "is_valid = 0 OR (is_available = 1 AND width IS NOT NULL AND height IS NOT NULL "
        "AND aspect_ratio IS NOT NULL AND file_size_kb IS NOT NULL AND file_size_kb > 0 "
        "AND format IS NOT NULL AND color_mode IS NOT NULL AND sha256 IS NOT NULL)",
        name="valid_image_has_metadata",
    ),
)

memes = Table(
    "memes", metadata,
    Column("meme_id", Integer, primary_key=True, autoincrement=False),
    Column("image_path", Text, ForeignKey("images.image_path"), nullable=False),
    Column("original_text", Text, nullable=False),
    Column("char_count", Integer, nullable=False),
    Column("word_count", Integer, nullable=False),
    CheckConstraint("typeof(meme_id) = 'integer' AND meme_id >= 0", name="valid_meme_id"),
    CheckConstraint("typeof(char_count) = 'integer' AND char_count >= 0", name="nonnegative_char_count"),
    CheckConstraint("typeof(word_count) = 'integer' AND word_count >= 0", name="nonnegative_word_count"),
    Index("ix_memes_image_path", "image_path"),
)

dataset_splits = Table(
    "dataset_splits", metadata,
    Column("meme_id", Integer, ForeignKey("memes.meme_id"), primary_key=True),
    Column("split", String, primary_key=True),
    Column("label", Integer, nullable=False),
    CheckConstraint("typeof(meme_id) = 'integer' AND meme_id >= 0", name="valid_membership_id"),
    CheckConstraint("typeof(label) = 'integer' AND label IN (0, 1)", name="binary_label"),
    CheckConstraint(Column("split").in_(SPLITS), name="supported_split"),
    Index("ix_dataset_splits_split", "split"),
)
