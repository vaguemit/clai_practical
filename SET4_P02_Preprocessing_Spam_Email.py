"""
Set 4 - Practical 2
CO1
Dataset: Spam Email Detection Dataset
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

DATASET_PATH = "C:/Users/Mit/Downloads/Datasets/Datasets/Spam Email Detection Dataset/spam_email_dataset.csv"
OUTPUT_PATH = "set4_p02_preprocessed.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set 4 Practical 2: Preprocessing and Feature Scaling"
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


def engineer_text_features(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    text_series = df[text_col].fillna("").astype(str)
    engineered = pd.DataFrame(index=df.index)
    engineered[f"{text_col}_char_count"] = text_series.str.len()
    engineered[f"{text_col}_word_count"] = text_series.str.split().str.len()
    engineered[f"{text_col}_digit_count"] = text_series.str.count(r"\d")
    engineered[f"{text_col}_uppercase_count"] = text_series.str.count(r"[A-Z]")

    remaining = df.drop(columns=[text_col])
    return pd.concat([remaining, engineered], axis=1)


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
        "spam",
        "is_spam",
        "label",
        "class",
        "target",
    ]
    target_col = args.target or infer_target_column(df, preferred_target_names)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' does not exist in the dataset.")

    df = df.dropna(subset=[target_col]).copy()
    X = df.drop(columns=[target_col])
    y = df[target_col]

    text_col = infer_text_column(df, target_col)
    if text_col and text_col in X.columns:
        X = engineer_text_features(X, text_col)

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

    print("Running Set 4 Practical 2")
    print("Dataset:", "Spam Email Detection Dataset")
    print("Task:", "Preprocessing and Feature Scaling")
    print("Dataset path:", dataset_file)
    print("Target column:", target_col)
    if text_col:
        print("Detected text column for feature engineering:", text_col)
    print("Original shape:", df.shape)
    print("Transformed shape:", processed_df.shape)
    print("Missing values before preprocessing:", int(df.isna().sum().sum()))
    print("Missing values after preprocessing:", int(processed_df.isna().sum().sum()))

    if mapping:
        print("Target encoding map:", mapping)

    print("Output written to:", output_file)


if __name__ == "__main__":
    main()
