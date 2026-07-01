"""
train_model.py
----------------
End-to-end training pipeline:
    1. Load and preprocess the dataset.
    2. Build combined TF-IDF + handcrafted feature matrix.
    3. Split into train/test sets.
    4. Train Logistic Regression, Naive Bayes, and Random Forest.
    5. Evaluate each model (accuracy, precision, recall, F1).
    6. Select the best-performing model automatically.
    7. Save the best model + feature builder to disk with joblib.
    8. Generate and save evaluation visualizations.

Run from the project root with:
    python src/train_model.py
"""

import os

import joblib
import matplotlib

matplotlib.use("Agg")  # non-interactive backend, safe for headless environments
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from data_preprocessing import load_dataset, preprocess_dataset
from feature_extraction import FeatureBuilder
from utils import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Paths (relative to project root, works whether script is run from
# project root or from inside src/)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "phishing_email.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "phishing_model.pkl")
FEATURE_BUILDER_PATH = os.path.join(MODEL_DIR, "feature_builder.pkl")
SCREENSHOT_DIR = os.path.join(BASE_DIR, "screenshots")

RANDOM_STATE = 42


def get_candidate_models() -> dict:
    """Return a dictionary of candidate models to train and compare."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Naive Bayes": MultinomialNB(),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def evaluate_model(model, X_test, y_test) -> dict:
    """Compute standard classification metrics for a fitted model.

    Args:
        model: A fitted scikit-learn classifier.
        X_test: Test feature matrix.
        y_test: True test labels.

    Returns:
        Dictionary containing accuracy, precision, recall, f1, predictions,
        and the full classification report string.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "y_pred": y_pred,
        "report": classification_report(
            y_test, y_pred, target_names=["Legitimate", "Phishing"], zero_division=0
        ),
    }
    return metrics


def plot_confusion_matrix(y_test, y_pred, model_name: str, save_path: str) -> None:
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legitimate", "Phishing"],
        yticklabels=["Legitimate", "Phishing"],
    )
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Saved confusion matrix plot to %s", save_path)


def plot_accuracy_comparison(results: dict, save_path: str) -> None:
    """Generate and save a bar chart comparing model accuracies."""
    names = list(results.keys())
    accuracies = [results[name]["accuracy"] for name in names]

    plt.figure(figsize=(6, 4))
    bars = plt.bar(names, accuracies, color=["#4C72B0", "#DD8452", "#55A868"])
    plt.ylim(0, 1.0)
    plt.ylabel("Accuracy")
    plt.title("Model Accuracy Comparison")
    for bar, acc in zip(bars, accuracies):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{acc:.2%}",
            ha="center",
            fontsize=9,
        )
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Saved accuracy comparison plot to %s", save_path)


def plot_feature_importance(model, feature_names, save_path: str, top_n: int = 20) -> None:
    """Generate and save a feature importance chart (Random Forest only)."""
    if not hasattr(model, "feature_importances_"):
        logger.info("Model does not support feature_importances_, skipping plot.")
        return

    importances = model.feature_importances_
    top_indices = importances.argsort()[-top_n:][::-1]
    top_features = [feature_names[i] for i in top_indices]
    top_values = importances[top_indices]

    plt.figure(figsize=(8, 6))
    sns.barplot(x=top_values, y=top_features, color="#4C72B0")
    plt.title(f"Top {top_n} Feature Importances (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info("Saved feature importance plot to %s", save_path)


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(SCREENSHOT_DIR, exist_ok=True)

    # 1. Load & preprocess dataset ------------------------------------------------
    raw_df = load_dataset(DATASET_PATH)
    df = preprocess_dataset(raw_df)

    # 2. Build combined feature matrix --------------------------------------------
    feature_builder = FeatureBuilder(max_features=3000)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        df[["email_text", "clean_text"]],
        df["label"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    logger.info("Building training feature matrix...")
    X_train = feature_builder.fit_transform(
        X_train_raw["email_text"], X_train_raw["clean_text"]
    )
    logger.info("Building test feature matrix...")
    X_test = feature_builder.transform(
        X_test_raw["email_text"], X_test_raw["clean_text"]
    )

    # 3. Train and evaluate multiple models -----------------------------------------
    models = get_candidate_models()
    results = {}

    for name, model in models.items():
        logger.info("Training %s...", name)
        model.fit(X_train, y_train)
        metrics = evaluate_model(model, X_test, y_test)
        metrics["model"] = model
        results[name] = metrics

        print(f"\n{'=' * 60}")
        print(f"Model: {name}")
        print(f"{'=' * 60}")
        print(f"Accuracy : {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall   : {metrics['recall']:.4f}")
        print(f"F1 Score : {metrics['f1']:.4f}")
        print("\nClassification Report:")
        print(metrics["report"])

    # 4. Select the best model automatically (by F1 score) --------------------------
    best_model_name = max(results, key=lambda name: results[name]["f1"])
    best_model = results[best_model_name]["model"]
    logger.info(
        "Best model selected: %s (F1 Score = %.4f)",
        best_model_name,
        results[best_model_name]["f1"],
    )

    # 5. Save the best model + feature builder ---------------------------------------
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(feature_builder, FEATURE_BUILDER_PATH)
    logger.info("Saved best model to %s", MODEL_PATH)
    logger.info("Saved feature builder to %s", FEATURE_BUILDER_PATH)

    # Also persist which model type won, for reference in predict.py / README
    with open(os.path.join(MODEL_DIR, "best_model_info.txt"), "w") as f:
        f.write(f"Best Model: {best_model_name}\n")
        f.write(f"Accuracy : {results[best_model_name]['accuracy']:.4f}\n")
        f.write(f"Precision: {results[best_model_name]['precision']:.4f}\n")
        f.write(f"Recall   : {results[best_model_name]['recall']:.4f}\n")
        f.write(f"F1 Score : {results[best_model_name]['f1']:.4f}\n")

    # 6. Generate visualizations -------------------------------------------------------
    plot_confusion_matrix(
        y_test,
        results[best_model_name]["y_pred"],
        best_model_name,
        os.path.join(SCREENSHOT_DIR, "confusion_matrix.png"),
    )
    plot_accuracy_comparison(
        results, os.path.join(SCREENSHOT_DIR, "accuracy_comparison.png")
    )

    # Feature importance only works for tree-based models (Random Forest)
    rf_model = results.get("Random Forest", {}).get("model")
    if rf_model is not None:
        plot_feature_importance(
            rf_model,
            feature_builder.get_feature_names(),
            os.path.join(SCREENSHOT_DIR, "feature_importance.png"),
        )

    print(f"\nTraining complete. Best model: {best_model_name}")
    print(f"Model artifacts saved in: {MODEL_DIR}")
    print(f"Visualizations saved in: {SCREENSHOT_DIR}")


if __name__ == "__main__":
    main()
