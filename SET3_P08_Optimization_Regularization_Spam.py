"""
Set 3 - Practical 8
CO4
Dataset: Spam Email Detection Dataset
Task: Optimization and Regularization
"""

import argparse

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from set3_common_utils import (
    build_tabular_preprocessor,
    choose_classification_stratify,
    infer_target_column,
    maybe_drop_id_columns,
    read_dataset,
    resolve_dataset_path,
)

DATASET_PATH = "C:/Users/Mit/Downloads/Datasets/Datasets/Spam Email Detection Dataset/spam_email_dataset.csv"
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set 3 Practical 8: Optimization and Regularization"
    )
    parser.add_argument("--dataset", default=DATASET_PATH, help="Dataset file path")
    parser.add_argument(
        "--target",
        default=None,
        help="Target column name (optional; inferred when omitted)",
    )
    return parser.parse_args()


def infer_text_column(df: pd.DataFrame, target_col: str) -> str | None:
    text_cols = [
        col
        for col in df.select_dtypes(include=["object", "string"]).columns
        if col != target_col
    ]
    if not text_cols:
        return None

    avg_lengths = {}
    for col in text_cols:
        non_null = df[col].dropna().astype(str)
        avg_lengths[col] = non_null.str.len().mean() if not non_null.empty else 0.0

    return max(avg_lengths, key=avg_lengths.get)


def encode_target(y: pd.Series) -> tuple[pd.Series, dict]:
    codes, labels = pd.factorize(y.astype(str), sort=True)
    mapping = {label: int(code) for code, label in enumerate(labels)}
    return pd.Series(codes, name=y.name), mapping


def evaluate_model(model, X_train, X_test, y_train, y_test) -> dict:
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    return {
        "train_accuracy": accuracy_score(y_train, train_pred),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "test_f1_weighted": f1_score(y_test, test_pred, average="weighted"),
    }


def main():
    args = parse_args()
    dataset_file = resolve_dataset_path(args.dataset, __file__)
    df = maybe_drop_id_columns(read_dataset(dataset_file))

    preferred_target_names = [
        "spam",
        "is_spam",
        "label",
        "class",
        "target",
        "category",
    ]
    target_col = args.target or infer_target_column(df, preferred_target_names)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' does not exist in the dataset.")

    df = df.dropna(subset=[target_col]).copy()
    y, mapping = encode_target(df[target_col])

    if y.nunique() < 2:
        raise ValueError("Target column must have at least two classes.")

    text_col = infer_text_column(df, target_col)
    stratify = choose_classification_stratify(y)
    rows = []

    if text_col:
        X = df[text_col].fillna("").astype(str)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify,
        )

        models = {
            "LogReg lbfgs + L2": Pipeline(
                steps=[
                    ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
                    (
                        "model",
                        LogisticRegression(
                            solver="lbfgs",
                            penalty="l2",
                            C=1.0,
                            max_iter=2000,
                        ),
                    ),
                ]
            ),
            "LogReg liblinear + L1": Pipeline(
                steps=[
                    ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
                    (
                        "model",
                        LogisticRegression(
                            solver="liblinear",
                            penalty="l1",
                            C=0.5,
                            max_iter=2000,
                        ),
                    ),
                ]
            ),
            "LogReg saga + ElasticNet": Pipeline(
                steps=[
                    ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
                    (
                        "model",
                        LogisticRegression(
                            solver="saga",
                            penalty="elasticnet",
                            l1_ratio=0.5,
                            C=1.0,
                            max_iter=2000,
                        ),
                    ),
                ]
            ),
        }
    else:
        X = df.drop(columns=[target_col])
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify,
        )

        models = {
            "SGD log_loss + L2": Pipeline(
                steps=[
                    ("preprocess", build_tabular_preprocessor(X_train, scale_numeric=True)),
                    (
                        "model",
                        SGDClassifier(
                            loss="log_loss",
                            penalty="l2",
                            alpha=0.0001,
                            max_iter=2000,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            "SGD log_loss + L1": Pipeline(
                steps=[
                    ("preprocess", build_tabular_preprocessor(X_train, scale_numeric=True)),
                    (
                        "model",
                        SGDClassifier(
                            loss="log_loss",
                            penalty="l1",
                            alpha=0.0001,
                            max_iter=2000,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            "SGD log_loss + ElasticNet": Pipeline(
                steps=[
                    ("preprocess", build_tabular_preprocessor(X_train, scale_numeric=True)),
                    (
                        "model",
                        SGDClassifier(
                            loss="log_loss",
                            penalty="elasticnet",
                            l1_ratio=0.5,
                            alpha=0.0001,
                            max_iter=2000,
                            random_state=42,
                        ),
                    ),
                ]
            ),
        }

    for model_name, model in models.items():
        metrics = evaluate_model(model, X_train, X_test, y_train, y_test)
        rows.append({"model": model_name, **metrics})

    results = pd.DataFrame(rows).sort_values(by="test_f1_weighted", ascending=False)

    print("Running Set 3 Practical 8")
    print("Dataset:", "Spam Email Detection Dataset")
    print("Task:", "Optimization and Regularization")
    print("Dataset path:", dataset_file)
    print("Target column:", target_col)
    print("Target encoding map:", mapping)

    if text_col:
        print("Detected text feature column:", text_col)
    else:
        print("No dedicated text column found; used tabular feature preprocessing.")

    print("\nModel comparison:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
