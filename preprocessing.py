import re
import pandas as pd
from pathlib import Path


def normalize_text(s): # in case there is any wierd whitespace handling needed
    return re.sub(r"\s+", " ", str(s)).strip()
 
 
def load_labeled_data(repo_dir): # this one for the labeled dataset, have to handle 3 files and combine
    repo_dir = Path(repo_dir)
    frames = []
    for fname in ["train_data.csv", "test_data.csv", "val_data.csv"]:
        df = pd.read_csv(repo_dir / "data" / fname)
        frames.append(df[["self_text", "created_time", "Sentiment"]])
    labeled = pd.concat(frames, ignore_index=True)
    labeled["text_key"] = labeled["self_text"].map(normalize_text)
    return labeled
 
 
def load_metadata(repo_dir): # another csv contains the same comments as the labeled data with additional info but no labels
    repo_dir = Path(repo_dir)
    meta = pd.read_csv(repo_dir / "data" / "complete_data_wo_stance_label.csv")
    keep = ["comment_id", "score", "self_text", "subreddit", "created_time", "post_id", "post_title"]
    meta = meta[keep].copy()
    meta["text_key"] = meta["self_text"].map(normalize_text)
    return meta
 
 
def integrate_labeled_with_metadata(labeled, meta):
    meta_dedup = meta.drop_duplicates(subset="text_key", keep="first")
    labeled_renamed = labeled.rename(
        columns={"created_time": "created_time_labeled_UNTRUSTED"})
    merged = labeled_renamed.merge(meta_dedup.drop(columns=["self_text"]),on="text_key", how="left")
    unmatched = merged["comment_id"].isna().sum()
    if unmatched:
        print(f"WARNING: {unmatched} labeled rows failed to match metadata.")
    return merged.drop(columns=["text_key"])
 
def clean_text_column(df: pd.DataFrame, col: str = "self_text"):
    df = df.copy()
    df[col] = df[col].astype(str)

    # HTML artifcats
    df[col] = df[col].str.replace("&gt;", ">", regex=False)
    df[col] = df[col].str.replace("&lt;", "<", regex=False)
    df[col] = df[col].str.replace("&amp;", "&", regex=False)

    # Drop rows from dead comments
    removed_mask = df[col].str.contains(r"^\s*\[(deleted|removed)\]\s*$",
                                         case=False, na=False, regex=True)
    if removed_mask.any():
        print(f"Dropping {removed_mask.sum()} [deleted]/[removed] rows")
    df = df.loc[~removed_mask].copy()

    df["char_len"] = df[col].str.len()
    return df


def load_extension_window(raw_csv_path: str,start_date: str = "2024-08-04",end_date: str = "2024-11-04",chunksize: int = 250_000):
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    keep_frames = []
    for chunk in pd.read_csv(raw_csv_path, chunksize=chunksize):
        chunk["created_time"] = pd.to_datetime(chunk["created_time"],
                                                errors="coerce")
        mask = chunk["created_time"].between(start, end)
        if mask.any():
            keep_frames.append(chunk.loc[mask])
    if not keep_frames:
        raise ValueError("No rows fell inside the extension window -- check "
                          "column name/format of created_time in your file.")
    return pd.concat(keep_frames, ignore_index=True)
 
