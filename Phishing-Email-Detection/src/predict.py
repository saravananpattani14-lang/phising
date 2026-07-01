"""
predict.py
-----------
Loads the trained model + feature builder and predicts whether a given
email is Phishing or Safe (Legitimate), along with a confidence probability.

Usage (from project root):
    python src/predict.py --text "Your email text here..."
    python src/predict.py --file path/to/email.txt
    python src/predict.py            # interactive mode
"""

import argparse
import os
import sys

import joblib
import pandas as pd

from utils import clean_text, get_logger

logger = get_logger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "phishing_model.pkl")
FEATURE_BUILDER_PATH = os.path.join(MODEL_DIR, "feature_builder.pkl")


def load_artifacts():
    """Load the trained model and fitted feature builder from disk.

    Returns:
        Tuple of (model, feature_builder).

    Raises:
        FileNotFoundError: If model artifacts are missing (i.e. training
            has not been run yet).
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(FEATURE_BUILDER_PATH):
        raise FileNotFoundError(
            "Model artifacts not found. Please run 'python src/train_model.py' "
            "first to train and save the model."
        )
    model = joblib.load(MODEL_PATH)
    feature_builder = joblib.load(FEATURE_BUILDER_PATH)
    return model, feature_builder


def predict_email(email_text: str, model, feature_builder) -> dict:
    """Predict whether a single email is phishing or legitimate.

    Args:
        email_text: Raw email text (subject + body).
        model: Trained classifier.
        feature_builder: Fitted FeatureBuilder instance.

    Returns:
        Dictionary with keys: label ('Phishing'/'Safe'), probability (float),
        and raw_prediction (0/1).
    """
    if not isinstance(email_text, str) or email_text.strip() == "":
        raise ValueError("Email text must be a non-empty string.")

    cleaned = clean_text(email_text)

    raw_series = pd.Series([email_text])
    clean_series = pd.Series([cleaned])

    X = feature_builder.transform(raw_series, clean_series)

    prediction = model.predict(X)[0]

    # Not all models expose predict_proba identically, but all three
    # (Logistic Regression, Naive Bayes, Random Forest) support it.
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)[0]
        confidence = probabilities[prediction]
    else:
        confidence = None

    label = "Phishing" if prediction == 1 else "Safe"

    return {
        "label": label,
        "probability": round(float(confidence), 4) if confidence is not None else None,
        "raw_prediction": int(prediction),
    }


def print_result(result: dict, email_preview: str) -> None:
    """Pretty-print a prediction result to the console."""
    preview = email_preview[:80].replace("\n", " ")
    print("\n" + "=" * 60)
    print(f"Email preview: {preview}...")
    print("-" * 60)
    if result["label"] == "Phishing":
        print(f"Prediction: 🚨 PHISHING")
    else:
        print(f"Prediction: ✅ SAFE")
    if result["probability"] is not None:
        print(f"Confidence: {result['probability']:.2%}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Predict whether an email is phishing or safe."
    )
    parser.add_argument("--text", type=str, help="Raw email text to classify.")
    parser.add_argument(
        "--file", type=str, help="Path to a .txt file containing the email text."
    )
    args = parser.parse_args()

    try:
        model, feature_builder = load_artifacts()
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)

    # Determine input source: --text, --file, or interactive prompt
    if args.text:
        email_text = args.text
    elif args.file:
        if not os.path.exists(args.file):
            logger.error("File not found: %s", args.file)
            sys.exit(1)
        with open(args.file, "r", encoding="utf-8") as f:
            email_text = f.read()
    else:
        print("Enter/paste the email text below. Press Ctrl+D (or Ctrl+Z on "
              "Windows) then Enter when finished:\n")
        email_text = sys.stdin.read()

    try:
        result = predict_email(email_text, model, feature_builder)
    except ValueError as e:
        logger.error(str(e))
        sys.exit(1)

    print_result(result, email_text)


if __name__ == "__main__":
    main()
