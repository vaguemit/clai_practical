"""
Set 4 - Practical 5
CO3
Dataset: Credit Risk and Loan Default Analysis Dataset
Task: k-Means Clustering
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from set3_common_utils import (
    build_tabular_preprocessor,
    maybe_drop_id_columns,
    read_dataset,
    resolve_dataset_path,
)

DATASET_PATH = "C:/Users/Mit/Downloads/Datasets/Datasets/Credit Risk & Loan Default Analysis Dataset/loan_risk_prediction_dataset.csv"
OUTPUT_PATH = "set4_p05_kmeans_clusters.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set 4 Practical 5: k-Means Clustering"
    )
    parser.add_argument("--dataset", default=DATASET_PATH, help="Dataset file path")
    parser.add_argument(
        "--output",
        default=OUTPUT_PATH,
        help="Output CSV path including cluster labels",
    )
    return parser.parse_args()


def remove_target_like_columns(df: pd.DataFrame) -> pd.DataFrame:
    target_like = {
        "target",
        "label",
        "class",
        "default",
        "loan_default",
        "credit_risk",
        "risk",
    }
    cols_to_drop = [col for col in df.columns if col.lower() in target_like]
    return df.drop(columns=cols_to_drop, errors="ignore")


def main():
    args = parse_args()
    dataset_file = resolve_dataset_path(args.dataset, __file__)
    df = maybe_drop_id_columns(read_dataset(dataset_file))
    feature_df = remove_target_like_columns(df)

    preprocessor = build_tabular_preprocessor(feature_df, scale_numeric=True)
    X_processed = preprocessor.fit_transform(feature_df)

    max_k = min(8, len(feature_df) - 1)
    if max_k < 2:
        raise ValueError("Not enough rows to run clustering. Add more samples.")

    scored_k = []
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_processed)
        score = silhouette_score(X_processed, labels)
        scored_k.append((k, score, model.inertia_))

    best_k, best_silhouette, _ = max(scored_k, key=lambda item: item[1])
    final_model = KMeans(n_clusters=best_k, random_state=42, n_init=10)
    final_labels = final_model.fit_predict(X_processed)

    clustered_df = df.copy()
    clustered_df["cluster"] = final_labels

    output_file = Path(args.output)
    if not output_file.is_absolute():
        output_file = Path(__file__).resolve().parent / output_file
    clustered_df.to_csv(output_file, index=False)

    score_table = pd.DataFrame(scored_k, columns=["k", "silhouette", "inertia"])

    print("Running Set 4 Practical 5")
    print("Dataset:", "Credit Risk and Loan Default Analysis Dataset")
    print("Task:", "k-Means Clustering")
    print("Dataset path:", dataset_file)
    print("Features used for clustering:", list(feature_df.columns))
    print("Best k:", best_k)
    print("Best silhouette score:", round(best_silhouette, 4))
    print("\nK selection summary:")
    print(score_table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nCluster counts:")
    print(clustered_df["cluster"].value_counts().sort_index().to_string())
    print("Output written to:", output_file)


if __name__ == "__main__":
    main()
