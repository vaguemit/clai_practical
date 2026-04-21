"""
Set 3 - Practical 1
CO1
Dataset: Breast Cancer Diagnosis Dataset
Task: Data Exploration and Profiling
"""

import argparse

import pandas as pd

from set3_common_utils import read_dataset, resolve_dataset_path

DATASET_PATH = "C:/Users/Mit/Downloads/Datasets/Datasets/Breast Cancer Diagnosis Dataset/Breast_cancer_Reseach (1).csv"
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set 3 Practical 1: Data Exploration and Profiling"
    )
    parser.add_argument(
        "--dataset",
        default=DATASET_PATH,
        help="Dataset file path (CSV/XLSX/JSON).",
    )
    return parser.parse_args()


def print_profile(df: pd.DataFrame) -> None:
    print("\n=== DATASET OVERVIEW ===")
    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")
    print("\nFeature columns:")
    print(list(df.columns))

    print("\n=== DATA TYPES ===")
    print(df.dtypes.to_string())

    missing = df.isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    print("\n=== MISSING VALUES ===")
    if missing.empty:
        print("No missing values found.")
    else:
        missing_pct = (missing / len(df) * 100).round(2)
        summary = pd.DataFrame({"missing_count": missing, "missing_%": missing_pct})
        print(summary.to_string())

    duplicates = int(df.duplicated().sum())
    print("\n=== DUPLICATES ===")
    print(f"Duplicate rows: {duplicates}")

    numeric_cols = df.select_dtypes(include="number").columns
    categorical_cols = df.select_dtypes(exclude="number").columns

    print("\n=== NUMERIC SUMMARY ===")
    if len(numeric_cols) == 0:
        print("No numeric columns available.")
    else:
        print(df[numeric_cols].describe().T.to_string())

    print("\n=== CATEGORICAL SUMMARY ===")
    if len(categorical_cols) == 0:
        print("No categorical columns available.")
    else:
        print(df[categorical_cols].describe().T.to_string())

    print("\n=== SAMPLE ROWS ===")
    print(df.head(5).to_string(index=False))


def main():
    args = parse_args()
    dataset_file = resolve_dataset_path(args.dataset, __file__)
    df = read_dataset(dataset_file)

    print("Running Set 3 Practical 1")
    print("Dataset:", "Breast Cancer Diagnosis Dataset")
    print("Task:", "Data Exploration and Profiling")
    print("Dataset path:", dataset_file)

    print_profile(df)


if __name__ == "__main__":
    main()
