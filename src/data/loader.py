"""Load source annotations into a split-aware DataFrame."""

import json
from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR, REQUIRED_COLUMNS, SPLITS


def load_metadata(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Read all five JSONL splits and preserve original captions and label values."""
    frames = []
    for split in SPLITS:
        path = raw_dir / f"{split}.jsonl"
        records = []
        try:
            with path.open(encoding="utf-8") as source:
                for line_number, line in enumerate(source, start=1):
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
                    if not isinstance(record, dict):
                        raise ValueError(f"{path}:{line_number}: expected a JSON object")
                    missing = set(REQUIRED_COLUMNS) - record.keys()
                    if missing:
                        raise ValueError(
                            f"{path}:{line_number}: missing columns {', '.join(sorted(missing))}"
                        )
                    row = {column: record[column] for column in REQUIRED_COLUMNS}
                    meme_id = row["id"]
                    if isinstance(meme_id, str) and meme_id.isascii() and meme_id.isdecimal():
                        digits = meme_id.lstrip("0") or "0"
                        if len(digits) <= 19:
                            row["id"] = int(digits)
                    records.append(row)
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"Cannot read metadata file {path}: {exc}") from exc

        if not records:
            raise ValueError(f"{path}: no metadata records")
        # Object dtype preserves types so the validator can reject malformed values.
        frames.append(pd.DataFrame(records, dtype=object).assign(split=split))
    return pd.concat(frames, ignore_index=True)
