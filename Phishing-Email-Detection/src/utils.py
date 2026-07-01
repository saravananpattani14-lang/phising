"""
utils.py
--------
Shared, reusable helper functions and constants used across the project:
- Regex patterns for URLs / special characters
- A curated list of common phishing "trigger" keywords
- Simple text cleaning helper
- Lightweight logging setup

Keeping these in one place avoids duplicating logic between
data_preprocessing.py, feature_extraction.py, train_model.py and predict.py.
"""

import logging
import re

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger with consistent formatting.

    Args:
        name: Usually pass __name__ from the calling module.

    Returns:
        A configured logging.Logger instance.
    """
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# Regex patterns (compiled once for performance)
# ---------------------------------------------------------------------------
URL_PATTERN = re.compile(
    r"(https?://\S+|www\.\S+|\b\S+\.(com|net|org|info|biz|top|click|support)\b\S*)",
    re.IGNORECASE,
)

SPECIAL_CHAR_PATTERN = re.compile(r"[!$%^&*()_+\-=\[\]{};':\"\\|,.<>\/?~`]")

DIGIT_PATTERN = re.compile(r"\d")

HTML_TAG_PATTERN = re.compile(r"<.*?>")

MULTI_SPACE_PATTERN = re.compile(r"\s+")

# ---------------------------------------------------------------------------
# Suspicious / phishing trigger keywords
# ---------------------------------------------------------------------------
# This list is intentionally broad and can be extended over time. It covers
# urgency cues, credential-harvesting cues, financial lures, and generic
# scam language commonly seen in phishing campaigns.
SUSPICIOUS_KEYWORDS = [
    "urgent", "verify", "suspended", "click here", "confirm your identity",
    "password", "account locked", "limited", "winner", "congratulations",
    "claim now", "act now", "immediately", "security alert", "update your",
    "bank account", "credit card", "ssn", "social security", "gift card",
    "free", "prize", "refund", "invoice", "payment failed", "unusual activity",
    "login", "unauthorized", "final notice", "expire", "reset your password",
    "verify your account", "avoid suspension", "click below", "act fast",
    "limited time", "you have won", "wire transfer", "IRS", "tax refund",
]


def clean_text(text: str) -> str:
    """Normalize raw email text for downstream processing.

    Steps:
        1. Handle non-string / missing input gracefully.
        2. Strip HTML tags.
        3. Lowercase the text.
        4. Collapse multiple whitespace characters into a single space.

    Args:
        text: Raw email text (subject + body).

    Returns:
        A cleaned, lowercase string. Returns an empty string on invalid input.
    """
    if not isinstance(text, str) or text.strip() == "":
        return ""

    text = HTML_TAG_PATTERN.sub(" ", text)          # remove HTML tags
    text = text.lower()                              # normalize case
    text = MULTI_SPACE_PATTERN.sub(" ", text).strip()  # collapse whitespace
    return text
