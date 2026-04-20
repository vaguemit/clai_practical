from pathlib import Path
from typing import Iterable, Optional, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def resolve_dataset_path(dataset_path: str, base_file: str) -> Path:
    """Resolve dataset path relative to the calling script location."""
    if not dataset_path:
        raise ValueError("Please provide a dataset path in DATASET_PATH or via --dataset.")

    path = Path(dataset_path).expanduser()
    if not path.is_absolute():
        path = Path(base_file).resolve().parent / path

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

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
