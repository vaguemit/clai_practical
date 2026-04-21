from pathlib import Path
from typing import Iterable, Optional, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_DATASET_ROOT = Path(r"C:\Users\Mit\Downloads\Datasets\Datasets")
SUPPORTED_DATASET_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}

# Map practical filename tokens to dataset folder names in DEFAULT_DATASET_ROOT.
SCRIPT_TOKEN_TO_DATASET_DIR = {
    "Breast_Cancer": "Breast Cancer Diagnosis Dataset",
    "Credit_Card_Fraud": "Credit Card Fraud Detection for Machine Learning",
    "Demand_Forecasting": "Demand forecasting dataset",
    "Employee_Salary": "Employee Salary Prediction Dataset",
    "Diabetes_Risk": "Diabetes_Risk_Prediction_Dataset",
    "Telco_Churn": "Telco Customer Churn Dataset",
    "Credit_Risk": "Credit Risk & Loan Default Analysis Dataset",
    "Spam": "Spam Email Detection Dataset",
    "Student_Performance": "Student Academic Performance",
    "Stroke_Risk": "Stroke Risk Dataset",
}


def _extension_priority(path: Path) -> int:
    order = [".csv", ".xlsx", ".xls", ".json"]
    try:
        return order.index(path.suffix.lower())
    except ValueError:
        return len(order)


def _collect_dataset_files(search_dir: Path) -> list:
    files = [
        path
        for path in search_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_DATASET_EXTENSIONS
    ]
    files.sort(key=lambda path: (_extension_priority(path), path.name.lower()))
    return files


def _infer_dataset_dir_from_script(base_file: str) -> Optional[str]:
    script_stem = Path(base_file).stem
    for token, dataset_dir in SCRIPT_TOKEN_TO_DATASET_DIR.items():
        if token in script_stem:
            return dataset_dir
    return None


def _select_dataset_file(dataset_root: Path, base_file: str) -> Path:
    dataset_dir_name = _infer_dataset_dir_from_script(base_file)
    if dataset_dir_name:
        dataset_dir = dataset_root / dataset_dir_name
        if dataset_dir.exists() and dataset_dir.is_dir():
            candidates = _collect_dataset_files(dataset_dir)
            if candidates:
                return candidates[0]

    all_files = _collect_dataset_files(dataset_root)
    if not all_files:
        raise FileNotFoundError(
            f"No dataset files found in: {dataset_root}"
        )

    # Fallback: score path matches against script words.
    script_words = {
        word
        for word in Path(base_file).stem.lower().replace("_", " ").split()
        if len(word) > 2
    }
    scored_files = []
    for path in all_files:
        haystack = str(path).lower().replace("_", " ")
        score = sum(1 for word in script_words if word in haystack)
        scored_files.append((score, path))

    scored_files.sort(key=lambda item: (-item[0], _extension_priority(item[1]), item[1].name.lower()))
    best_score, best_path = scored_files[0]
    if best_score <= 0:
        raise ValueError(
            "Could not auto-detect dataset file from directory. "
            "Please pass --dataset with the exact file path."
        )

    return best_path


def resolve_dataset_path(dataset_path: str, base_file: str) -> Path:
    """Resolve a dataset file path from an explicit path or dataset directory."""
    if dataset_path:
        path = Path(dataset_path).expanduser()
        if not path.is_absolute():
            path = Path(base_file).resolve().parent / path
    else:
        path = DEFAULT_DATASET_ROOT

    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")

    if path.is_dir():
        return _select_dataset_file(path, base_file)

    return path


def read_dataset(path: Path) -> pd.DataFrame:
    """Read common tabular file formats with a CSV fallback."""
    suffix = path.suffix.lower()

    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        return pd.read_json(path)

    try:
        df = pd.read_csv(path)
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")

    if df.shape[1] == 1:
        try:
            df = pd.read_csv(path, sep=None, engine="python")
        except Exception:
            pass

    return df


def infer_target_column(
    df: pd.DataFrame,
    preferred_names: Iterable[str],
    default_to_last: bool = True,
) -> str:
    """Infer target column by matching common names, then fallback to last column."""
    lower_to_actual = {col.lower(): col for col in df.columns}

    for name in preferred_names:
        actual = lower_to_actual.get(name.lower())
        if actual is not None:
            return actual

    if default_to_last:
        return df.columns[-1]

    raise ValueError(
        "Could not infer target column. Please set TARGET_COLUMN explicitly in the script."
    )


def _make_one_hot_encoder() -> OneHotEncoder:
    """Build OneHotEncoder compatible with old and new scikit-learn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def split_feature_types(df: pd.DataFrame) -> Tuple[list, list]:
    numeric_cols = [
        col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])
    ]
    categorical_cols = [col for col in df.columns if col not in numeric_cols]
    return numeric_cols, categorical_cols


def build_tabular_preprocessor(
    X: pd.DataFrame,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Create preprocessing pipeline for mixed numeric/categorical tabular data."""
    numeric_cols, categorical_cols = split_feature_types(X)

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    transformers = []
    if numeric_cols:
        transformers.append(("num", Pipeline(steps=numeric_steps), numeric_cols))

    if categorical_cols:
        cat_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", _make_one_hot_encoder()),
            ]
        )
        transformers.append(("cat", cat_pipeline, categorical_cols))

    if not transformers:
        raise ValueError("No usable feature columns found after dropping target.")

    return ColumnTransformer(transformers=transformers)


def maybe_drop_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop obvious ID-like columns that are usually non-predictive."""
    id_like = [
        col
        for col in df.columns
        if col.lower() in {"id", "customerid", "customer_id", "index"}
    ]
    return df.drop(columns=id_like, errors="ignore")


def choose_classification_stratify(y: pd.Series) -> Optional[pd.Series]:
    """Return y for stratification only when it is safe to do so."""
    value_counts = y.value_counts(dropna=False)
    if value_counts.min() < 2:
        return None
    return y
