"""
Set 3 - Practical 9
CO5
Dataset: Student Academic Performance
Task: Hyperparameter Tuning
"""

import argparse

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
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
        description="Set 3 Practical 9: Hyperparameter Tuning (Grid and Random Search)"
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

    if regression_mode:
        y = pd.to_numeric(y_raw, errors="coerce")
        valid_mask = y.notna()
        X = X.loc[valid_mask]
        y = y.loc[valid_mask]

        estimator = RandomForestRegressor(random_state=42)
        scoring = "r2"
        param_grid = {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5],
        }
        param_dist = {
            "model__n_estimators": [80, 120, 160, 200, 280],
            "model__max_depth": [None, 8, 12, 16, 24],
            "model__min_samples_split": [2, 4, 6, 8],
            "model__min_samples_leaf": [1, 2, 4],
        }

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
        )
    else:
        y = prepare_classification_target(y_raw)
        estimator = RandomForestClassifier(random_state=42, class_weight="balanced")
        scoring = "f1_weighted"
        param_grid = {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5],
        }
        param_dist = {
            "model__n_estimators": [80, 120, 160, 200, 280],
            "model__max_depth": [None, 8, 12, 16, 24],
            "model__min_samples_split": [2, 4, 6, 8],
            "model__min_samples_leaf": [1, 2, 4],
        }

        stratify = choose_classification_stratify(y)
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify,
        )

    base_pipeline = Pipeline(
        steps=[
            ("preprocess", build_tabular_preprocessor(X_train, scale_numeric=False)),
            ("model", estimator),
        ]
    )

    grid_search = GridSearchCV(
        estimator=base_pipeline,
        param_grid=param_grid,
        cv=5,
        scoring=scoring,
        n_jobs=-1,
    )
    random_search = RandomizedSearchCV(
        estimator=base_pipeline,
        param_distributions=param_dist,
        n_iter=10,
        cv=5,
        scoring=scoring,
        random_state=42,
        n_jobs=-1,
    )

    grid_search.fit(X_train, y_train)
    random_search.fit(X_train, y_train)

    grid_best = grid_search.best_estimator_
    random_best = random_search.best_estimator_

    grid_pred = grid_best.predict(X_test)
    random_pred = random_best.predict(X_test)

    if regression_mode:
        grid_primary = r2_score(y_test, grid_pred)
        random_primary = r2_score(y_test, random_pred)
        grid_rmse = mean_squared_error(y_test, grid_pred) ** 0.5
        random_rmse = mean_squared_error(y_test, random_pred) ** 0.5
    else:
        grid_primary = f1_score(y_test, grid_pred, average="weighted")
        random_primary = f1_score(y_test, random_pred, average="weighted")
        grid_acc = accuracy_score(y_test, grid_pred)
        random_acc = accuracy_score(y_test, random_pred)

    print("Running Set 3 Practical 9")
    print("Dataset:", "Student Academic Performance")
    print("Task:", "Hyperparameter Tuning")
    print("Dataset path:", dataset_file)
    print("Target column:", target_col)
    print("Mode:", "Regression" if regression_mode else "Classification")

    print("\nGrid Search best params:", grid_search.best_params_)
    print("Random Search best params:", random_search.best_params_)

    if regression_mode:
        print("\nGrid Search test R2:", round(grid_primary, 4))
        print("Grid Search test RMSE:", round(grid_rmse, 4))
        print("Random Search test R2:", round(random_primary, 4))
        print("Random Search test RMSE:", round(random_rmse, 4))
    else:
        print("\nGrid Search test F1 (weighted):", round(grid_primary, 4))
        print("Grid Search test Accuracy:", round(grid_acc, 4))
        print("Random Search test F1 (weighted):", round(random_primary, 4))
        print("Random Search test Accuracy:", round(random_acc, 4))


if __name__ == "__main__":
    main()
