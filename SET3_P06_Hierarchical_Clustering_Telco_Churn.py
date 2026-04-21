"""
Set 3 - Practical 6
CO3
Dataset: Telco Customer Churn Dataset
Task: Hierarchical Clustering
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from set3_common_utils import (
    build_tabular_preprocessor,
    maybe_drop_id_columns,
    read_dataset,
    resolve_dataset_path,
)

DATASET_PATH = "C:/Users/Mit/Downloads/Datasets/Datasets/Telco Customer Churn Dataset/Telco-Customer-Churn.csv"
OUTPUT_PATH = "set3_p06_hierarchical_clusters.csv"
PLOT_PATH = "set3_p06_dendrogram.png"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set 3 Practical 6: Hierarchical Clustering with Dendrogram"
    )
    parser.add_argument("--dataset", default=DATASET_PATH, help="Dataset file path")
    parser.add_argument(
        "--output",
        default=OUTPUT_PATH,
        help="Output CSV path including cluster labels",
    )
    parser.add_argument(
        "--plot",
        default=PLOT_PATH,
        help="Output image path for dendrogram",
    )
    return parser.parse_args()


def remove_target_like_columns(df: pd.DataFrame) -> pd.DataFrame:
    target_like = {
        "target",
        "label",
        "class",
        "churn",
        "customer_status",
        "status",
    }
    cols_to_drop = [col for col in df.columns if col.lower() in target_like]
    return df.drop(columns=cols_to_drop, errors="ignore")


def make_agglomerative(n_clusters: int) -> AgglomerativeClustering:
    try:
        return AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="euclidean",
            linkage="ward",
        )
    except TypeError:
        return AgglomerativeClustering(
            n_clusters=n_clusters,
            affinity="euclidean",
            linkage="ward",
        )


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

    linkage_matrix = linkage(X_processed, method="ward")

    scored_k = []
    for k in range(2, max_k + 1):
        model = make_agglomerative(k)
        labels = model.fit_predict(X_processed)
        score = silhouette_score(X_processed, labels)
        scored_k.append((k, score))

    best_k, best_silhouette = max(scored_k, key=lambda item: item[1])
    final_model = make_agglomerative(best_k)
    final_labels = final_model.fit_predict(X_processed)

    clustered_df = df.copy()
    clustered_df["cluster"] = final_labels

    output_file = Path(args.output)
    if not output_file.is_absolute():
        output_file = Path(__file__).resolve().parent / output_file
    clustered_df.to_csv(output_file, index=False)

    plot_file = Path(args.plot)
    if not plot_file.is_absolute():
        plot_file = Path(__file__).resolve().parent / plot_file

    plt.figure(figsize=(12, 5))
    dendrogram(linkage_matrix, truncate_mode="level", p=5)
    plt.title("Hierarchical Clustering Dendrogram (truncated)")
    plt.xlabel("Sample index or cluster size")
    plt.ylabel("Distance")
    plt.tight_layout()
    plt.savefig(plot_file, dpi=150)
    plt.close()

    score_table = pd.DataFrame(scored_k, columns=["k", "silhouette"])

    print("Running Set 3 Practical 6")
    print("Dataset:", "Telco Customer Churn Dataset")
    print("Task:", "Hierarchical Clustering")
    print("Dataset path:", dataset_file)
    print("Features used for clustering:", list(feature_df.columns))
    print("Best k:", best_k)
    print("Best silhouette score:", round(best_silhouette, 4))
    print("\nK selection summary:")
    print(score_table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nCluster counts:")
    print(clustered_df["cluster"].value_counts().sort_index().to_string())
    print("Cluster output written to:", output_file)
    print("Dendrogram saved to:", plot_file)


if __name__ == "__main__":
    main()
