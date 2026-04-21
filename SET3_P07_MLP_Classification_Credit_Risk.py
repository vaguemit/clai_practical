"""
Set 3 - Practical 7
CO4
Dataset: Credit Risk and Loan Default Analysis Dataset
Task: MLP Classification
"""

import argparse

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from set3_common_utils import (
    build_tabular_preprocessor,
    choose_classification_stratify,
    infer_target_column,
    maybe_drop_id_columns,
    read_dataset,
    resolve_dataset_path,
)

DATASET_PATH = "C:/Users/Mit/Downloads/Datasets/Datasets/Credit Risk & Loan Default Analysis Dataset/loan_risk_prediction_dataset.csv"
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set 3 Practical 7: MLP Classification"
    )
    parser.add_argument("--dataset", default=DATASET_PATH, help="Dataset file path")
    parser.add_argument(
        "--target",
        default=None,
        help="Target column name (optional; inferred when omitted)",
    )
    return parser.parse_args()


def prepare_target_for_classification(y: pd.Series) -> tuple[pd.Series, dict | None]:
    if pd.api.types.is_numeric_dtype(y) and y.nunique(dropna=True) > 15:
        threshold = y.median()
        y_binned = (y >= threshold).astype(int)
        return y_binned, {f"<{threshold:.3f}": 0, f">={threshold:.3f}": 1}

    if pd.api.types.is_numeric_dtype(y):
        return y.astype(int), None

    codes, labels = pd.factorize(y.astype(str), sort=True)
    mapping = {label: int(code) for code, label in enumerate(labels)}
    return pd.Series(codes, name=y.name), mapping


def main():
    args = parse_args()
    dataset_file = resolve_dataset_path(args.dataset, __file__)
    df = maybe_drop_id_columns(read_dataset(dataset_file))

    preferred_target_names = [
        "default",
        "loan_default",
        "credit_risk",
        "risk",
        "class",
        "target",
        "label",
    ]
    target_col = args.target or infer_target_column(df, preferred_target_names)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' does not exist in the dataset.")

    df = df.dropna(subset=[target_col]).copy()
    X = df.drop(columns=[target_col])
    y, target_mapping = prepare_target_for_classification(df[target_col])

    stratify = choose_classification_stratify(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    model = Pipeline(
        steps=[
            ("preprocess", build_tabular_preprocessor(X_train, scale_numeric=True)),
            (
                "model",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    alpha=0.0005,
                    max_iter=400,
                    early_stopping=True,
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1_weighted = f1_score(y_test, y_pred, average="weighted")

    print("Running Set 3 Practical 7")
    print("Dataset:", "Credit Risk and Loan Default Analysis Dataset")
    print("Task:", "MLP Classification")
    print("Dataset path:", dataset_file)
    print("Target column:", target_col)

    if target_mapping:
        print("Target encoding info:", target_mapping)

    print("Accuracy:", round(accuracy, 4))
    print("F1 (weighted):", round(f1_weighted, 4))


if __name__ == "__main__":
    main()
