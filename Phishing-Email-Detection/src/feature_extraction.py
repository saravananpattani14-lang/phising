"""
feature_extraction.py
-----------------------
Extracts handcrafted (rule-based) features from email text and combines
them with TF-IDF text vectors to build the final feature matrix used for
model training and prediction.

Handcrafted features:
    - num_urls            : count of URLs found in the email
    - has_url              : binary flag, 1 if at least one URL present
    - suspicious_keyword_count : count of known phishing trigger phrases
    - email_length          : total character length of the email
    - special_char_count    : count of special/punctuation characters
    - digit_count            : count of numeric digits
    - uppercase_ratio        : ratio of uppercase letters to total letters
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from utils import (
    DIGIT_PATTERN,
    SPECIAL_CHAR_PATTERN,
    SUSPICIOUS_KEYWORDS,
    URL_PATTERN,
    get_logger,
)

logger = get_logger(__name__)


def extract_handcrafted_features(raw_text: str) -> dict:
    """Compute handcrafted features for a single raw email string.

    Args:
        raw_text: The original (uncleaned) email text, so that things like
            uppercase ratio and URL casing are preserved.

    Returns:
        Dictionary of feature_name -> value.
    """
    if not isinstance(raw_text, str) or len(raw_text) == 0:
        raw_text = ""

    urls = URL_PATTERN.findall(raw_text)
    num_urls = len(urls)

    lower_text = raw_text.lower()
    suspicious_keyword_count = sum(
        1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_text
    )

    email_length = len(raw_text)
    special_char_count = len(SPECIAL_CHAR_PATTERN.findall(raw_text))
    digit_count = len(DIGIT_PATTERN.findall(raw_text))

    letters = [c for c in raw_text if c.isalpha()]
    uppercase_letters = [c for c in letters if c.isupper()]
    uppercase_ratio = (
        len(uppercase_letters) / len(letters) if len(letters) > 0 else 0.0
    )

    return {
        "num_urls": num_urls,
        "has_url": 1 if num_urls > 0 else 0,
        "suspicious_keyword_count": suspicious_keyword_count,
        "email_length": email_length,
        "special_char_count": special_char_count,
        "digit_count": digit_count,
        "uppercase_ratio": round(uppercase_ratio, 4),
    }


def build_handcrafted_feature_matrix(raw_texts: pd.Series) -> pd.DataFrame:
    """Build a DataFrame of handcrafted features for a series of raw emails.

    Args:
        raw_texts: pandas Series containing the original (uncleaned) email text.

    Returns:
        DataFrame where each row corresponds to one email and each column
        is one handcrafted feature.
    """
    logger.info("Extracting handcrafted features for %d emails...", len(raw_texts))
    features = raw_texts.apply(extract_handcrafted_features)
    feature_df = pd.DataFrame(list(features))
    return feature_df


class FeatureBuilder:
    """Wraps TF-IDF vectorization + handcrafted features into one object.

    This class is fit once on training data and then reused (via joblib)
    to transform new/unseen emails consistently at prediction time.
    """

    def __init__(self, max_features: int = 3000):
        # ngram_range=(1,2) captures both single words and short phrases
        # (e.g. "click here"), which are strong phishing signals.
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words="english",
        )
        self.handcrafted_columns = [
            "num_urls",
            "has_url",
            "suspicious_keyword_count",
            "email_length",
            "special_char_count",
            "digit_count",
            "uppercase_ratio",
        ]
        self.is_fitted = False

    def fit_transform(self, raw_texts: pd.Series, clean_texts: pd.Series) -> csr_matrix:
        """Fit TF-IDF + build handcrafted features on training data.

        Args:
            raw_texts: Original uncleaned email text (for handcrafted features).
            clean_texts: Cleaned/lowercased email text (for TF-IDF).

        Returns:
            Combined sparse feature matrix (TF-IDF + handcrafted features).
        """
        logger.info("Fitting TF-IDF vectorizer on training data...")
        tfidf_matrix = self.tfidf.fit_transform(clean_texts)

        handcrafted_df = build_handcrafted_feature_matrix(raw_texts)
        handcrafted_matrix = csr_matrix(handcrafted_df[self.handcrafted_columns].values)

        self.is_fitted = True
        combined = hstack([tfidf_matrix, handcrafted_matrix]).tocsr()
        logger.info("Combined feature matrix shape: %s", combined.shape)
        return combined

    def transform(self, raw_texts: pd.Series, clean_texts: pd.Series) -> csr_matrix:
        """Transform new data using the already-fitted TF-IDF vectorizer.

        Args:
            raw_texts: Original uncleaned email text.
            clean_texts: Cleaned/lowercased email text.

        Returns:
            Combined sparse feature matrix.

        Raises:
            RuntimeError: If called before fit_transform().
        """
        if not self.is_fitted:
            raise RuntimeError(
                "FeatureBuilder must be fit (via fit_transform) before calling transform()."
            )

        tfidf_matrix = self.tfidf.transform(clean_texts)
        handcrafted_df = build_handcrafted_feature_matrix(raw_texts)
        handcrafted_matrix = csr_matrix(handcrafted_df[self.handcrafted_columns].values)

        return hstack([tfidf_matrix, handcrafted_matrix]).tocsr()

    def get_feature_names(self) -> np.ndarray:
        """Return combined feature names (TF-IDF vocab + handcrafted names)."""
        tfidf_names = self.tfidf.get_feature_names_out()
        return np.concatenate([tfidf_names, np.array(self.handcrafted_columns)])
