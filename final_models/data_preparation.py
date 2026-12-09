"""EDA and the channel-separated split used by the final training run."""

import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


DEFAULT_CSV = Path(__file__).resolve().parents[1] / "Final_data.csv"


def title_key(title):
    return " ".join(unicodedata.normalize("NFKC", title).casefold().split())


def read_titles(path):
    columns = ["video_id", "channel_id", "title", "final_label"]
    frame = pd.read_csv(path, usecols=columns, keep_default_na=False,
                        dtype={"video_id": str, "channel_id": str, "title": str})
    if frame.video_id.eq("").any() or not frame.video_id.is_unique:
        raise ValueError("Each row must have a nonempty, unique video_id.")
    if frame.channel_id.eq("").any() or not frame.final_label.isin([0, 1]).all():
        raise ValueError("Every row needs a channel_id and a binary final_label.")
    frame["title_key"] = frame.title.map(title_key)
    return frame


def split_by_channel(raw):
    data = raw.loc[raw.title_key.ne("")].copy().reset_index(drop=True)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    data["split"] = "train"
    for name, (_, held) in zip(("test", "validation"), folds.split(data, data.final_label, data.channel_id)):
        data.loc[held, "split"] = name

    # Keep a repeated title in the highest-priority split: test, then validation, then train.
    test_keys = set(data.loc[data.split.eq("test"), "title_key"])
    valid_keys = set(data.loc[data.split.eq("validation"), "title_key"])
    overlap = ((data.split.eq("validation") & data.title_key.isin(test_keys))
               | (data.split.eq("train") & data.title_key.isin(test_keys | valid_keys)))
    data = data.loc[~overlap]
    for key in ("channel_id", "title_key"):
        if data.groupby(key).split.nunique().gt(1).any():
            raise ValueError(f"{key} occurs in more than one split.")
    parts = {name: data.loc[data.split.eq(name)].reset_index(drop=True)
             for name in ("train", "validation", "test")}
    if any(set(part.final_label) != {0, 1} for part in parts.values()):
        raise ValueError("Each split must contain both labels.")
    return parts


def describe(raw, parts):
    """Print aggregate quality checks and train-only writing statistics by class."""
    quality = raw.loc[raw.title_key.ne("")].groupby("title_key").final_label.agg(["size", "nunique"])
    print(f"Input: {len(raw)} videos, {raw.channel_id.nunique()} channels")
    print(f"Empty titles: {raw.title_key.eq('').sum()}, repeated title groups: {quality['size'].gt(1).sum()}, "
          f"title groups with conflicting labels: {quality['nunique'].gt(1).sum()}")
    retained = sum(len(part) for part in parts.values())
    print(f"Rows removed for cross-split title overlap: {raw.title_key.ne('').sum() - retained}")
    rows = [{"split": key, "videos": len(part), "channels": part.channel_id.nunique(),
             "non_clickbait": part.final_label.eq(0).sum(), "clickbait": part.final_label.eq(1).sum()}
            for key, part in parts.items()]
    print(pd.DataFrame(rows).set_index("split").to_string())
    train = parts["train"]
    writing = pd.DataFrame({"characters": train.title.str.len(),
                            "words": train.title.str.split().str.len(),
                            "exclamations": train.title.str.count("!"),
                            "questions": train.title.str.count(r"\?")})
    print("\nMean title statistics on train, by label")
    print(writing.groupby(train.final_label).mean().round(3).to_string())
