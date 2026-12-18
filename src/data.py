"""Dataset loading, validation, and deduplication utilities."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "SMSSpamCollection"
LABEL_MAP = {"ham": 0, "spam": 1}
REVERSE_LABEL_MAP = {0: "ham", 1: "spam"}


def load_sms_dataset(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    *,
    deduplicate: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load the tab-separated SMS Spam Collection dataset.

    Returns a tuple of ``(dataframe, stats)`` where ``dataframe`` contains
    columns ``label`` ("ham" | "spam"), ``target`` (0 | 1), and ``message``.
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}. "
            "Place the UCI 'SMSSpamCollection' file in the project root."
        )

    # quoting=3 (QUOTE_NONE) avoids truncating SMS messages with unmatched quotes.
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
        quoting=3,
        dtype=str,
        keep_default_na=False,
    )

    raw_rows = int(len(df))
    df["label"] = df["label"].str.strip().str.lower()
    df["message"] = df["message"].str.strip()

    # Keep only valid rows with non-empty text and known labels.
    valid_mask = df["label"].isin(LABEL_MAP) & (df["message"] != "")
    df = df.loc[valid_mask].copy()
    dropped_invalid = raw_rows - int(len(df))

    raw_ham = int((df["label"] == "ham").sum())
    raw_spam = int((df["label"] == "spam").sum())

    # Remove duplicate messages to avoid train/test data leakage.
    duplicates_removed = 0
    if deduplicate:
        before = len(df)
        df = df.drop_duplicates(subset=["message"], keep="first").reset_index(drop=True)
        duplicates_removed = before - int(len(df))
    else:
        df = df.reset_index(drop=True)

    df["target"] = df["label"].map(LABEL_MAP).astype(int)

    stats = {
        "raw_rows": raw_rows,
        "dropped_invalid": dropped_invalid,
        "raw_ham": raw_ham,
        "raw_spam": raw_spam,
        "duplicates_removed": duplicates_removed,
        "final_rows": int(len(df)),
        "final_ham": int((df["target"] == 0).sum()),
        "final_spam": int((df["target"] == 1).sum()),
    }
    return df, stats
