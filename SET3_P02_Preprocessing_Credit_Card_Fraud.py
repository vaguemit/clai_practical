"""
Set 3 - Practical 2
CO1
Dataset: Credit Card Fraud Detection for Machine Learning
Task: Preprocessing and Feature Scaling
"""

import argparse
from pathlib import Path

import pandas as pd

from set3_common_utils import (
    build_tabular_preprocessor,
    infer_target_column,
    maybe_drop_id_columns,
    read_dataset,
    resolve_dataset_path,
)

DATASET_PATH = "C:/Users/Mit/Downloads/Datasets/Datasets/Credit Card Fraud Detection for Machine Learning/credit_card_frauds.csv"
OUTPUT_PATH = "set3_p02_preprocessed.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set 3 Practical 2: Preprocessing and Feature Scaling"
    )
    parser.add_argument("--dataset", default=DATASET_PATH, help="Dataset file path")
    parser.add_argument(
        "--target",
        default=None,
        help="Target column name (optional; inferred when omitted)",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT_PATH,
        help="Output CSV path for transformed data",
    )
    return parser.parse_args()


def encode_target(y: pd.Series) -> tuple[pd.Series, dict | None]:
    if pd.api.types.is_numeric_dtype(y):
        return y.reset_index(drop=True), None

    codes, unique_values = pd.factorize(y.astype(str), sort=True)
    mapping = {value: int(code) for code, value in enumerate(unique_values)}
    encoded = pd.Series(codes, name=y.name)
    return encoded, mapping


def safe_feature_names(X_transformed, preprocessor):
    try:
        return preprocessor.get_feature_names_out()
    except Exception:
        return [f"feature_{i}" for i in range(X_transformed.shape[1])]


def main():
    args = parse_args()
    dataset_file = resolve_dataset_path(args.dataset, __file__)
    df = maybe_drop_id_columns(read_dataset(dataset_file))

    preferred_target_names = [
        "class",
        "is_fraud",
        "fraud",
        "target",
        "label",
        "default",
        "status",
    ]
    target_col = args.target or infer_target_column(df, preferred_target_names)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' does not exist in the dataset.")

    df = df.dropna(subset=[target_col]).copy()
    X = df.drop(columns=[target_col])
    y = df[target_col]

    preprocessor = build_tabular_preprocessor(X, scale_numeric=True)
    X_transformed = preprocessor.fit_transform(X)
    feature_names = safe_feature_names(X_transformed, preprocessor)

    processed_df = pd.DataFrame(X_transformed, columns=feature_names)
    y_encoded, mapping = encode_target(y)
    processed_df[target_col] = y_encoded.values

    output_file = Path(args.output)
    if not output_file.is_absolute():
        output_file = Path(__file__).resolve().parent / output_file
    processed_df.to_csv(output_file, index=False)

    print("Running Set 3 Practical 2")
    print("Dataset:", "Credit Card Fraud Detection for Machine Learning")
    print("Task:", "Preprocessing and Feature Scaling")
    print("Dataset path:", dataset_file)
    print("Target column:", target_col)
    print("Original shape:", df.shape)
    print("Transformed shape:", processed_df.shape)
    print("Missing values before preprocessing:", int(df.isna().sum().sum()))
    print("Missing values after preprocessing:", int(processed_df.isna().sum().sum()))

    if mapping:
        print("Target encoding map:", mapping)

    print("Output written to:", output_file)


if __name__ == "__main__":
    main()
