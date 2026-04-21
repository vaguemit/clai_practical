"""
Set 4 - Practical 4
CO2
Dataset: Employee Salary Prediction Dataset
Task: k-NN and Decision Tree
"""

import argparse

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from set3_common_utils import (
    build_tabular_preprocessor,
    choose_classification_stratify,
    infer_target_column,
    maybe_drop_id_columns,
    read_dataset,
    resolve_dataset_path,
)

DATASET_PATH = "C:/Users/Mit/Downloads/Datasets/Datasets/Employee Salary Prediction Dataset/job_salary_prediction_dataset.csv"
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set 4 Practical 4: k-NN and Decision Tree classification"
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
        "salary",
        "salary_class",
        "salary_range",
        "income",
        "target",
        "label",
        "class",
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

    models = {
        "k-NN": Pipeline(
            steps=[
                ("preprocess", build_tabular_preprocessor(X_train, scale_numeric=True)),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocess", build_tabular_preprocessor(X_train, scale_numeric=False)),
                (
                    "model",
                    DecisionTreeClassifier(
                        random_state=42,
                        max_depth=6,
                        min_samples_leaf=2,
                    ),
                ),
            ]
        ),
    }

    rows = []
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        rows.append(
            {
                "model": model_name,
                "accuracy": accuracy_score(y_test, y_pred),
                "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            }
        )

    results = pd.DataFrame(rows).sort_values(by="f1_weighted", ascending=False)

    print("Running Set 4 Practical 4")
    print("Dataset:", "Employee Salary Prediction Dataset")
    print("Task:", "k-NN and Decision Tree")
    print("Dataset path:", dataset_file)
    print("Target column:", target_col)

    if target_mapping:
        print("Target encoding info:", target_mapping)

    print("\nModel comparison:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
