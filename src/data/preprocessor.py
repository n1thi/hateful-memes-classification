"""Prepare normalized tables from validated annotations and images."""

import pandas as pd


def prepare_tables(
    records: pd.DataFrame, images: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build images, memes, and split memberships in dependency order."""
    memes = (
        records[["id", "img", "text"]]
        .drop_duplicates("id")
        .rename(columns={"id": "meme_id", "img": "image_path", "text": "original_text"})
    )
    memes["char_count"] = memes["original_text"].str.len()
    memes["word_count"] = memes["original_text"].str.split().str.len()
    memberships = records[["id", "split", "label"]].rename(columns={"id": "meme_id"})

    for frame, key in (
        (images, ["image_path"]),
        (memes, ["meme_id"]),
        (memberships, ["meme_id", "split"]),
    ):
        if frame[key].isna().any().any() or frame.duplicated(key).any():
            raise ValueError(f"Invalid primary key: {', '.join(key)}")

    if not memes["image_path"].isin(images["image_path"]).all():
        raise ValueError("Meme references an image absent from the image table")
    if not memberships["meme_id"].isin(memes["meme_id"]).all():
        raise ValueError("Split membership references an unknown meme")
    return images, memes, memberships
