"""
Set 4 - Practical 10
CO5
Dataset: Credit Card Fraud Detection for Machine Learning
Task: Ensemble Methods
"""

import argparse

import pandas as pd
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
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

DATASET_PATH = "C:/Users/Mit/Downloads/Datasets/Datasets/Credit Card Fraud Detection for Machine Learning/credit_card_frauds.csv"
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Set 4 Practical 10: Ensemble Methods for Credit Card Fraud"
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


def evaluate_model(model, X_train, X_test, y_train, y_test, is_binary: bool) -> dict:
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    result = {
        "accuracy": accuracy_score(y_test, predictions),
        "f1_weighted": f1_score(y_test, predictions, average="weighted"),
    }

    if is_binary and hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)[:, 1]
        result["roc_auc"] = roc_auc_score(y_test, probabilities)
    else:
        result["roc_auc"] = float("nan")

    return result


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
    y, target_mapping = prepare_target_for_classification(df[target_col])

    if y.nunique() < 2:
        raise ValueError("Target column must have at least two classes.")

    stratify = choose_classification_stratify(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    ensemble_models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            class_weight="balanced",
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "AdaBoost": AdaBoostClassifier(random_state=42),
        "Voting Ensemble": VotingClassifier(
            estimators=[
                (
                    "rf",
                    RandomForestClassifier(
                        n_estimators=150,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
                ("gb", GradientBoostingClassifier(random_state=42)),
                ("ab", AdaBoostClassifier(random_state=42)),
            ],
            voting="soft",
        ),
    }

    rows = []
    is_binary = y.nunique() == 2

    for model_name, estimator in ensemble_models.items():
        model = Pipeline(
            steps=[
                ("preprocess", build_tabular_preprocessor(X_train, scale_numeric=False)),
                ("model", estimator),
            ]
        )
        metrics = evaluate_model(model, X_train, X_test, y_train, y_test, is_binary)
        rows.append({"model": model_name, **metrics})

    results = pd.DataFrame(rows).sort_values(by="f1_weighted", ascending=False)

    print("Running Set 4 Practical 10")
    print("Dataset:", "Credit Card Fraud Detection for Machine Learning")
    print("Task:", "Ensemble Methods")
    print("Dataset path:", dataset_file)
    print("Target column:", target_col)

    if target_mapping:
        print("Target encoding info:", target_mapping)

    print("\nEnsemble model comparison:")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
