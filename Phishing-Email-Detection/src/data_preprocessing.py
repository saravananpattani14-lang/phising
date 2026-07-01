"""
data_preprocessing.py
----------------------
Handles loading the raw dataset from CSV and preparing it for feature
extraction: validation, cleaning, deduplication, and basic sanity checks.
"""

import os

import pandas as pd

from utils import clean_text, get_logger

logger = get_logger(__name__)


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load the phishing email dataset from a CSV file.

    Expected columns:
        - email_text : raw email subject + body text
        - label      : 1 for phishing, 0 for legitimate

    Args:
        csv_path: Path to the dataset CSV file.

    Returns:
        A pandas DataFrame with the raw dataset.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            "Please make sure dataset/phishing_email.csv exists."
        )

    logger.info("Loading dataset from %s", csv_path)
    df = pd.read_csv(csv_path)

    required_columns = {"email_text", "label"}
    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"Dataset must contain columns {required_columns}, "
            f"found {set(df.columns)} instead."
        )

    logger.info("Loaded %d rows.", len(df))
    return df


def preprocess_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate the raw dataset.

    Steps:
        1. Drop rows with missing email text or label.
        2. Drop exact duplicate emails.
        3. Apply text cleaning (lowercase, strip HTML, normalize whitespace).
        4. Ensure labels are integers (0 or 1).

    Args:
        df: Raw DataFrame from load_dataset().

    Returns:
        A cleaned DataFrame with an added 'clean_text' column.
    """
    initial_len = len(df)

    # Drop missing values in required columns
    df = df.dropna(subset=["email_text", "label"]).copy()

    # Drop duplicate emails to avoid data leakage between train/test splits
    df = df.drop_duplicates(subset=["email_text"]).copy()

    # Ensure label column is integer type (0 = legitimate, 1 = phishing)
    df["label"] = df["label"].astype(int)
    df = df[df["label"].isin([0, 1])]

    # Apply text cleaning from utils.py
    df["clean_text"] = df["email_text"].apply(clean_text)

    # Remove rows that became empty after cleaning
    df = df[df["clean_text"].str.len() > 0].reset_index(drop=True)

    removed = initial_len - len(df)
    logger.info(
        "Preprocessing complete. Removed %d invalid/duplicate rows. "
        "%d rows remain.",
        removed,
        len(df),
    )
    return df


if __name__ == "__main__":
    # Quick manual test when running this file directly
    dataset_path = os.path.join("..", "dataset", "phishing_email.csv")
    raw_df = load_dataset(dataset_path)
    clean_df = preprocess_dataset(raw_df)
    print(clean_df.head())
    print("\nLabel distribution:\n", clean_df["label"].value_counts())
