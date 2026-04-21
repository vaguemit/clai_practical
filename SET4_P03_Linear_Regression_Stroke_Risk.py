"""
Set 4 - Practical 3
CO2
Dataset: Stroke Risk Dataset
Task: Linear Regression
"""

import argparse

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from set3_common_utils import (
    build_tabular_preprocessor,
    infer_target_column,
    maybe_drop_id_columns,
    read_dataset,
    resolve_dataset_path,
)

DATASET_PATH = "C:/Users/Mit/Downloads/Datasets/Datasets/Stroke Risk Dataset/healthcare-dataset-stroke-data.csv"
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set 4 Practical 3: Linear Regression for Stroke Risk"
    )
    parser.add_argument("--dataset", default=DATASET_PATH, help="Dataset file path")
    parser.add_argument(
        "--target",
        default=None,
        help="Target column name (optional; inferred when omitted)",
    )
    return parser.parse_args()


def to_regression_target(y_raw: pd.Series) -> tuple[pd.Series, str]:
    y_numeric = pd.to_numeric(y_raw, errors="coerce")
    if y_numeric.notna().sum() > 0:
        return y_numeric, "numeric"

    codes, _ = pd.factorize(y_raw.astype(str), sort=True)
    return pd.Series(codes, index=y_raw.index, name=y_raw.name), "encoded-categorical"


def main():
    args = parse_args()
    dataset_file = resolve_dataset_path(args.dataset, __file__)
    df = maybe_drop_id_columns(read_dataset(dataset_file))

    preferred_target_names = [
        "stroke_risk_score",
        "risk_score",
        "risk",
        "stroke",
        "target",
        "label",
        "y",
    ]
    target_col = args.target or infer_target_column(df, preferred_target_names)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' does not exist in the dataset.")

    y_all, y_mode = to_regression_target(df[target_col])
    valid_mask = y_all.notna()
    if valid_mask.sum() == 0:
        raise ValueError(f"Unable to build regression target from '{target_col}'.")

    X = df.loc[valid_mask].drop(columns=[target_col])
    y = y_all.loc[valid_mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    model = Pipeline(
        steps=[
            ("preprocess", build_tabular_preprocessor(X_train, scale_numeric=True)),
            ("model", LinearRegression()),
        ]
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    r2 = r2_score(y_test, y_pred)

    print("Running Set 4 Practical 3")
    print("Dataset:", "Stroke Risk Dataset")
    print("Task:", "Linear Regression")
    print("Dataset path:", dataset_file)
    print("Target column:", target_col)
    print("Target mode:", y_mode)
    print("Training rows:", len(X_train))
    print("Test rows:", len(X_test))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))


if __name__ == "__main__":
    main()
