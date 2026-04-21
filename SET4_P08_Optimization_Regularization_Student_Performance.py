"""
Set 4 - Practical 8
CO4
Dataset: Student Academic Performance
Task: Optimization and Regularization
"""

import argparse

import pandas as pd
from sklearn.linear_model import SGDClassifier, SGDRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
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

DATASET_PATH = "C:/Users/Mit/Downloads/Datasets/Datasets/Student Academic Performance/student_exam_performance_dataset (1).csv"
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set 4 Practical 8: Optimization and Regularization"
    )
    parser.add_argument("--dataset", default=DATASET_PATH, help="Dataset file path")
    parser.add_argument(
        "--target",
        default=None,
        help="Target column name (optional; inferred when omitted)",
    )
    return parser.parse_args()


def is_regression_target(y: pd.Series) -> bool:
    if not pd.api.types.is_numeric_dtype(y):
        return False
    unique_values = y.nunique(dropna=True)
    threshold = max(20, int(0.05 * len(y)))
    return unique_values > threshold


def prepare_classification_target(y: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(y):
        if y.nunique(dropna=True) > 15:
            median = y.median()
            return (y >= median).astype(int)
        return y.astype(int)

    codes, _ = pd.factorize(y.astype(str), sort=True)
    return pd.Series(codes, name=y.name)


def main():
    args = parse_args()
    dataset_file = resolve_dataset_path(args.dataset, __file__)
    df = maybe_drop_id_columns(read_dataset(dataset_file))

    preferred_target_names = [
        "final_grade",
        "grade",
        "score",
        "result",
        "performance",
        "target",
        "label",
    ]
    target_col = args.target or infer_target_column(df, preferred_target_names)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' does not exist in the dataset.")

    df = df.dropna(subset=[target_col]).copy()
    X = df.drop(columns=[target_col])
    y_raw = df[target_col]

    regression_mode = is_regression_target(y_raw)

    rows = []
    if regression_mode:
        y = pd.to_numeric(y_raw, errors="coerce")
        valid_mask = y.notna()
        X = X.loc[valid_mask]
        y = y.loc[valid_mask]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
        )

        models = {
            "SGD + L2": SGDRegressor(
                loss="squared_error",
                penalty="l2",
                alpha=0.0001,
                max_iter=3000,
                random_state=42,
            ),
            "SGD + L1": SGDRegressor(
                loss="squared_error",
                penalty="l1",
                alpha=0.0001,
                max_iter=3000,
                random_state=42,
            ),
            "SGD + ElasticNet": SGDRegressor(
                loss="squared_error",
                penalty="elasticnet",
                l1_ratio=0.5,
                alpha=0.0001,
                max_iter=3000,
                random_state=42,
            ),
        }

        for model_name, estimator in models.items():
            model = Pipeline(
                steps=[
                    ("preprocess", build_tabular_preprocessor(X_train, scale_numeric=True)),
                    ("model", estimator),
                ]
            )
            model.fit(X_train, y_train)
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            rows.append(
                {
                    "model": model_name,
                    "train_rmse": mean_squared_error(y_train, train_pred) ** 0.5,
                    "test_rmse": mean_squared_error(y_test, test_pred) ** 0.5,
                    "test_r2": r2_score(y_test, test_pred),
                }
            )

        results = pd.DataFrame(rows).sort_values(by="test_r2", ascending=False)
    else:
        y = prepare_classification_target(y_raw)
        stratify = choose_classification_stratify(y)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify,
        )

        models = {
            "SGD + L2": SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=0.0001,
                max_iter=3000,
                random_state=42,
            ),
            "SGD + L1": SGDClassifier(
                loss="log_loss",
                penalty="l1",
                alpha=0.0001,
                max_iter=3000,
                random_state=42,
            ),
            "SGD + ElasticNet": SGDClassifier(
                loss="log_loss",
                penalty="elasticnet",
                l1_ratio=0.5,
                alpha=0.0001,
                max_iter=3000,
                random_state=42,
            ),
        }

        for model_name, estimator in models.items():
            model = Pipeline(
                steps=[
                    ("preprocess", build_tabular_preprocessor(X_train, scale_numeric=True)),
                    ("model", estimator),
                ]
            )
            model.fit(X_train, y_train)
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            rows.append(
                {
                    "model": model_name,
                    "train_accuracy": accuracy_score(y_train, train_pred),
                    "test_accuracy": accuracy_score(y_test, test_pred),
                    "test_f1_weighted": f1_score(y_test, test_pred, average="weighted"),
                }
            )

        results = pd.DataFrame(rows).sort_values(
            by="test_f1_weighted", ascending=False
        )

    print("Running Set 4 Practical 8")
    print("Dataset:", "Student Academic Performance")
    print("Task:", "Optimization and Regularization")
    print("Dataset path:", dataset_file)
    print("Target column:", target_col)
    print("Mode:", "Regression" if regression_mode else "Classification")

    print("\nModel comparison:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
