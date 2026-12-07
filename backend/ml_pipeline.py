import base64
import io
import math
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def read_csv_bytes(file_bytes: bytes, filename: str = "dataset.csv") -> pd.DataFrame:
    """Parse uploaded CSV bytes into a DataFrame with clear validation errors."""
    if not file_bytes or len(file_bytes.strip()) == 0:
        raise ValueError(f"The uploaded file '{filename}' is empty.")

    last_error: Optional[Exception] = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding=encoding)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise ValueError(f"The CSV file '{filename}' contains no data.") from exc
        except pd.errors.ParserError as exc:
            raise ValueError(
                f"Could not parse '{filename}' as a valid CSV file: {exc}"
            ) from exc
    else:
        raise ValueError(
            f"Could not decode '{filename}' as UTF-8 or Latin-1 text."
        ) from last_error

    if df.empty or len(df) == 0:
        raise ValueError(f"The CSV file '{filename}' has headers but no data rows.")
    if len(df.columns) == 0:
        raise ValueError(f"The CSV file '{filename}' has no columns.")

    # Clean whitespace around column names if any
    df.columns = [str(col).strip() for col in df.columns]
    return df


def _clean_json_value(val: Any) -> Any:
    """Convert pandas/numpy values to JSON-safe Python primitives."""
    if val is None:
        return None
    if isinstance(val, (float, np.floating)):
        if math.isnan(float(val)) or math.isinf(float(val)):
            return None
        return round(float(val), 6)
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if pd.isna(val):
        return None
    return str(val) if not isinstance(val, (int, float, str, bool)) else val


def dataframe_to_records(df: pd.DataFrame, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Convert DataFrame rows into JSON-serializable dictionaries."""
    subset = df.head(limit) if limit is not None else df
    records: List[Dict[str, Any]] = []
    for _, row in subset.iterrows():
        records.append({col: _clean_json_value(row[col]) for col in subset.columns})
    return records


def suggest_ml_task(series: pd.Series) -> Dict[str, Any]:
    """
    Suggest whether the target column represents Classification or Regression.
    Considers data type, fractional values, cardinality ratio, and unique count.
    """
    non_null = series.dropna()
    if len(non_null) == 0:
        return {
            "suggested_task": "classification",
            "reason": "Target column has no non-null values; defaulting to Classification.",
        }

    unique_count = int(non_null.nunique())
    total_count = len(non_null)

    if pd.api.types.is_bool_dtype(non_null):
        return {
            "suggested_task": "classification",
            "reason": "Target column is boolean (True/False), which is a Classification task.",
        }

    if not pd.api.types.is_numeric_dtype(non_null):
        return {
            "suggested_task": "classification",
            "reason": f"Target column contains categorical/text values ({unique_count} unique classes).",
        }

    # Numeric column: check for continuous decimals vs discrete integer labels
    numeric_vals = pd.to_numeric(non_null, errors="coerce").dropna()
    has_decimals = bool(((numeric_vals % 1) != 0).any())

    if unique_count <= 2:
        return {
            "suggested_task": "classification",
            "reason": f"Target column has {unique_count} distinct numeric values (binary target).",
        }

    if has_decimals:
        return {
            "suggested_task": "regression",
            "reason": f"Target column contains continuous decimal values ({unique_count} unique values).",
        }

    unique_ratio = unique_count / max(total_count, 1)
    if unique_count <= 10 and unique_ratio <= 0.2:
        return {
            "suggested_task": "classification",
            "reason": (
                f"Target column contains {unique_count} discrete integer values "
                f"({unique_ratio:.1%} of rows), typical of class labels."
            ),
        }

    return {
        "suggested_task": "regression",
        "reason": f"Target column contains {unique_count} distinct numeric values suitable for Regression.",
    }


def inspect_dataset(df: pd.DataFrame, filename: str) -> Dict[str, Any]:
    """Compute overview statistics, missing values, duplicates, and preview rows."""
    if len(df.columns) < 2:
        raise ValueError(
            "Dataset must contain at least 2 columns (at least 1 feature and 1 target)."
        )

    columns_info: List[Dict[str, Any]] = []
    missing_counts: Dict[str, int] = {}

    for col in df.columns:
        series = df[col]
        missing = int(series.isna().sum())
        missing_counts[col] = missing
        inferred = "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"
        task_hint = suggest_ml_task(series)
        columns_info.append(
            {
                "name": col,
                "dtype": str(series.dtype),
                "inferred_type": inferred,
                "missing_count": missing,
                "unique_count": int(series.nunique(dropna=True)),
                "suggested_task": task_hint["suggested_task"],
                "task_reason": task_hint["reason"],
            }
        )

    return {
        "filename": filename,
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "columns": columns_info,
        "column_names": list(df.columns),
        "preview": dataframe_to_records(df, limit=5),
        "missing_values": missing_counts,
        "total_missing": int(sum(missing_counts.values())),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def _safe_metric(val: float) -> Optional[float]:
    if val is None or math.isnan(val) or math.isinf(val):
        return None
    return round(float(val), 4)


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray],
    n_classes: int,
) -> Dict[str, Optional[float]]:
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    roc_auc: Optional[float] = None
    if y_score is not None:
        try:
            if n_classes == 2:
                scores_pos = y_score[:, 1] if y_score.ndim == 2 else y_score
                roc_auc = roc_auc_score(y_true, scores_pos)
            elif n_classes > 2 and y_score.ndim == 2 and y_score.shape[1] == n_classes:
                # Only valid if all classes appear in y_true
                if len(np.unique(y_true)) == n_classes:
                    roc_auc = roc_auc_score(
                        y_true, y_score, multi_class="ovr", average="weighted"
                    )
        except Exception:
            roc_auc = None

    return {
        "accuracy": _safe_metric(acc),
        "precision": _safe_metric(prec),
        "recall": _safe_metric(rec),
        "f1_score": _safe_metric(f1),
        "roc_auc": _safe_metric(roc_auc) if roc_auc is not None else None,
    }


def _compute_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Optional[float]]:
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = math.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {
        "mae": _safe_metric(mae),
        "mse": _safe_metric(mse),
        "rmse": _safe_metric(rmse),
        "r2_score": _safe_metric(r2),
    }


def _build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    missing_numeric_strategy: str,
    missing_categorical_strategy: str,
    scale_features: bool,
) -> ColumnTransformer:
    transformers = []

    if numeric_cols:
        num_steps: List[Tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy=missing_numeric_strategy))
        ]
        if scale_features:
            num_steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), numeric_cols))

    if categorical_cols:
        if missing_categorical_strategy == "constant":
            cat_imputer = SimpleImputer(strategy="constant", fill_value="Missing")
        else:
            cat_imputer = SimpleImputer(strategy="most_frequent")
        cat_steps: List[Tuple[str, Any]] = [
            ("imputer", cat_imputer),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
        transformers.append(("cat", Pipeline(cat_steps), categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def train_and_evaluate(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: List[str],
    task_type: str,
    test_size: float = 0.2,
    missing_numeric_strategy: str = "median",
    missing_categorical_strategy: str = "most_frequent",
    remove_duplicates: bool = True,
    scale_features: bool = True,
) -> Dict[str, Any]:
    """
    Preprocess dataset without data leakage, train all suitable models,
    compare performance, select the best model, and serialize it with Joblib.
    """
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' was not found in the dataset.")

    if not feature_columns:
        raise ValueError("Please select at least one independent variable (feature).")

    if target_column in feature_columns:
        raise ValueError("The target variable cannot be included in the independent variables.")

    missing_features = [c for c in feature_columns if c not in df.columns]
    if missing_features:
        raise ValueError(f"Selected feature columns not found: {', '.join(missing_features)}")

    if not (0.1 <= test_size <= 0.45):
        raise ValueError("Test split ratio must be between 0.10 (10%) and 0.45 (45%).")

    if task_type not in ("classification", "regression"):
        raise ValueError("Task type must be either 'classification' or 'regression'.")

    total_original_rows = int(len(df))
    work_df = df[feature_columns + [target_column]].copy()

    # Count missing values in selected columns before cleaning
    original_missing_cells = int(work_df.isna().sum().sum())

    # Drop rows with missing target
    rows_before_target_drop = len(work_df)
    work_df = work_df.dropna(subset=[target_column])
    target_missing_dropped = int(rows_before_target_drop - len(work_df))

    if len(work_df) < 6:
        raise ValueError(
            "Insufficient valid rows after removing missing target values (need at least 6 rows)."
        )

    # Remove duplicate rows if enabled
    duplicates_removed = 0
    if remove_duplicates:
        before_dup = len(work_df)
        work_df = work_df.drop_duplicates().reset_index(drop=True)
        duplicates_removed = int(before_dup - len(work_df))

    # Optional drop strategy for missing feature values
    feature_rows_dropped = 0
    if missing_numeric_strategy == "drop" or missing_categorical_strategy == "drop":
        before_drop = len(work_df)
        work_df = work_df.dropna().reset_index(drop=True)
        feature_rows_dropped = int(before_drop - len(work_df))

    final_dataset_size = int(len(work_df))
    if final_dataset_size < 6:
        raise ValueError(
            f"Only {final_dataset_size} rows remain after preprocessing. At least 6 rows are required to train and test models."
        )

    X = work_df[feature_columns].copy()
    y_raw = work_df[target_column].copy()

    # Identify numerical vs categorical feature columns
    numeric_cols = [c for c in feature_columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in feature_columns if c not in numeric_cols]

    if not numeric_cols and not categorical_cols:
        raise ValueError("No usable numeric or categorical feature columns found.")

    # Convert categorical columns to string so OneHotEncoder handles mixed types cleanly
    for col in categorical_cols:
        X[col] = X[col].where(X[col].isna(), X[col].astype(str))

    label_encoder: Optional[LabelEncoder] = None
    stratified_used = False

    if task_type == "classification":
        y_str = y_raw.astype(str) if not pd.api.types.is_numeric_dtype(y_raw) else y_raw
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_str)
        n_classes = len(label_encoder.classes_)
        if n_classes < 2:
            raise ValueError(
                "Classification requires at least 2 distinct target classes."
            )

        # Use stratified split when every class has >= 2 samples and test set fits all classes
        class_counts = pd.Series(y).value_counts()
        min_class_count = int(class_counts.min())
        expected_test_rows = int(round(final_dataset_size * test_size))
        can_stratify = min_class_count >= 2 and expected_test_rows >= n_classes

        if can_stratify:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            stratified_used = True
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
    else:
        try:
            y = pd.to_numeric(y_raw, errors="raise").to_numpy(dtype=float)
        except Exception as exc:
            raise ValueError(
                f"Regression requires a numeric target column, but '{target_column}' contains non-numeric values. "
                "Please switch the task type to Classification or choose a numeric target."
            ) from exc
        n_classes = 0
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )

    if len(X_train) < 3 or len(X_test) < 1:
        raise ValueError(
            "Dataset is too small to split into valid training and testing sets."
        )

    num_strategy_for_imputer = (
        "median" if missing_numeric_strategy == "drop" else missing_numeric_strategy
    )
    cat_strategy_for_imputer = (
        "most_frequent"
        if missing_categorical_strategy == "drop"
        else missing_categorical_strategy
    )

    if task_type == "classification":
        n_neighbors = max(1, min(5, len(X_train)))
        models: List[Tuple[str, Any, bool]] = [
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42), True),
            ("Decision Tree Classifier", DecisionTreeClassifier(random_state=42), False),
            ("Random Forest Classifier", RandomForestClassifier(n_estimators=100, random_state=42), False),
            ("K-Nearest Neighbors", KNeighborsClassifier(n_neighbors=n_neighbors), True),
            ("Support Vector Machine", SVC(probability=True, random_state=42), True),
            ("Gradient Boosting Classifier", GradientBoostingClassifier(random_state=42), False),
        ]
    else:
        models = [
            ("Linear Regression", LinearRegression(), True),
            ("Decision Tree Regressor", DecisionTreeRegressor(random_state=42), False),
            ("Random Forest Regressor", RandomForestRegressor(n_estimators=100, random_state=42), False),
            ("Gradient Boosting Regressor", GradientBoostingRegressor(random_state=42), False),
            ("Support Vector Regressor", SVR(), True),
        ]

    results: List[Dict[str, Any]] = []
    trained_pipelines: Dict[str, Pipeline] = {}

    for model_name, estimator, requires_scaling in models:
        try:
            # Always scale numerical features when user enabled scaling,
            # or when the algorithm is distance/linear-based (requires_scaling=True)
            use_scaling = scale_features or requires_scaling
            preprocessor = _build_preprocessor(
                numeric_cols=numeric_cols,
                categorical_cols=categorical_cols,
                missing_numeric_strategy=num_strategy_for_imputer,
                missing_categorical_strategy=cat_strategy_for_imputer,
                scale_features=use_scaling,
            )
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", estimator),
                ]
            )
            # Fit ONLY on training data to prevent data leakage
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)

            if task_type == "classification":
                y_score = None
                if hasattr(pipeline, "predict_proba"):
                    try:
                        y_score = pipeline.predict_proba(X_test)
                    except Exception:
                        y_score = None
                elif hasattr(pipeline, "decision_function"):
                    try:
                        y_score = pipeline.decision_function(X_test)
                    except Exception:
                        y_score = None

                metrics = _compute_classification_metrics(
                    y_test, y_pred, y_score, n_classes
                )
            else:
                metrics = _compute_regression_metrics(y_test, y_pred)

            results.append(
                {
                    "model_name": model_name,
                    "model_type": type(estimator).__name__,
                    "status": "Trained",
                    "error": None,
                    "metrics": metrics,
                }
            )
            trained_pipelines[model_name] = pipeline
        except Exception as exc:
            results.append(
                {
                    "model_name": model_name,
                    "model_type": type(estimator).__name__,
                    "status": "Failed",
                    "error": str(exc),
                    "metrics": {},
                }
            )

    successful = [r for r in results if r["status"] == "Trained"]
    if not successful:
        raise ValueError(
            "All models failed to train on this dataset. Please check your data types and selected columns."
        )

    if task_type == "classification":
        primary_metric = "f1_score"
        primary_metric_label = "F1-Score"
        best_entry = max(
            successful,
            key=lambda r: (
                r["metrics"].get("f1_score") or -1.0,
                r["metrics"].get("accuracy") or -1.0,
            ),
        )
        selection_explanation = (
            "Selected using weighted F1-Score because it balances Precision and Recall "
            "and remains reliable even when class distributions are imbalanced."
        )
    else:
        primary_metric = "r2_score"
        primary_metric_label = "R² Score"
        best_entry = max(
            successful,
            key=lambda r: (
                r["metrics"].get("r2_score")
                if r["metrics"].get("r2_score") is not None
                else float("-inf"),
                -(r["metrics"].get("rmse") or float("inf")),
            ),
        )
        selection_explanation = (
            "Selected using R² Score (Coefficient of Determination), which measures how well "
            "the model explains variance in the continuous target variable."
        )

    best_model_name = best_entry["model_name"]
    best_score = best_entry["metrics"].get(primary_metric)
    best_pipeline = trained_pipelines[best_model_name]

    # Mark best model in results list
    for r in results:
        r["is_best"] = r["model_name"] == best_model_name

    # Serialize the complete fitted preprocessing + model pipeline using Joblib
    model_bundle = {
        "pipeline": best_pipeline,
        "task_type": task_type,
        "model_name": best_model_name,
        "model_type": best_entry["model_type"],
        "primary_metric": primary_metric_label,
        "primary_score": best_score,
        "target_column": target_column,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "label_encoder": label_encoder,
    }

    buffer = io.BytesIO()
    joblib.dump(model_bundle, buffer)
    buffer.seek(0)
    model_bytes = buffer.read()
    model_base64 = base64.b64encode(model_bytes).decode("ascii")

    return {
        "task_type": task_type,
        "preprocessing_summary": {
            "total_original_rows": total_original_rows,
            "duplicates_removed": duplicates_removed,
            "missing_values_handled": original_missing_cells,
            "target_missing_dropped": target_missing_dropped,
            "feature_rows_dropped": feature_rows_dropped,
            "final_dataset_size": final_dataset_size,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size_ratio": test_size,
            "stratified_split": stratified_used,
            "numeric_features": numeric_cols,
            "categorical_features": categorical_cols,
            "scaling_applied": scale_features,
        },
        "primary_metric": primary_metric,
        "primary_metric_label": primary_metric_label,
        "selection_explanation": selection_explanation,
        "results": results,
        "best_model": {
            "model_name": best_model_name,
            "model_type": best_entry["model_type"],
            "score": best_score,
            "metric_label": primary_metric_label,
            "status": "Trained & Saved (Joblib)",
            "filename": "best_model.joblib",
            "model_size_bytes": len(model_bytes),
        },
        "model_base64": model_base64,
    }


def predict_test_dataset(
    test_df: pd.DataFrame,
    model_bytes: bytes,
) -> Dict[str, Any]:
    """
    Load the saved Joblib model bundle, validate test columns,
    apply the fitted preprocessing + model pipeline, and return predictions.
    """
    try:
        bundle = joblib.load(io.BytesIO(model_bytes))
    except Exception as exc:
        raise ValueError(f"Failed to load saved Joblib model: {exc}") from exc

    required_keys = {"pipeline", "feature_columns", "task_type", "target_column"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
        raise ValueError("Invalid model file format. Please retrain and use best_model.joblib.")

    pipeline: Pipeline = bundle["pipeline"]
    feature_columns: List[str] = bundle["feature_columns"]
    categorical_columns: List[str] = bundle.get("categorical_columns", [])
    label_encoder: Optional[LabelEncoder] = bundle.get("label_encoder")
    task_type: str = bundle["task_type"]
    target_column: str = bundle["target_column"]

    missing_cols = [col for col in feature_columns if col not in test_df.columns]
    if missing_cols:
        raise ValueError(
            f"Test dataset is missing required feature column(s): {', '.join(missing_cols)}"
        )

    X_test_df = test_df[feature_columns].copy()
    for col in categorical_columns:
        if col in X_test_df.columns:
            X_test_df[col] = X_test_df[col].where(
                X_test_df[col].isna(), X_test_df[col].astype(str)
            )

    raw_preds = pipeline.predict(X_test_df)
    if label_encoder is not None:
        display_preds = label_encoder.inverse_transform(raw_preds)
    else:
        display_preds = raw_preds

    output_df = test_df.copy()
    output_df["Prediction"] = display_preds

    # Optional evaluation if test dataset also includes actual target values
    evaluation_metrics: Optional[Dict[str, Any]] = None
    if target_column in test_df.columns:
        valid_mask = test_df[target_column].notna()
        if valid_mask.sum() > 0:
            try:
                y_actual_raw = test_df.loc[valid_mask, target_column]
                preds_valid = raw_preds[valid_mask.to_numpy()]
                if task_type == "classification" and label_encoder is not None:
                    y_actual_str = (
                        y_actual_raw.astype(str)
                        if not pd.api.types.is_numeric_dtype(y_actual_raw)
                        else y_actual_raw
                    )
                    # Only score if all actual labels were seen during training
                    known = set(label_encoder.classes_)
                    if set(y_actual_str).issubset(known):
                        y_actual_enc = label_encoder.transform(y_actual_str)
                        y_score = None
                        if hasattr(pipeline, "predict_proba"):
                            try:
                                y_score = pipeline.predict_proba(X_test_df.loc[valid_mask])
                            except Exception:
                                y_score = None
                        evaluation_metrics = _compute_classification_metrics(
                            y_actual_enc,
                            preds_valid,
                            y_score,
                            len(label_encoder.classes_),
                        )
                elif task_type == "regression":
                    y_actual_num = pd.to_numeric(y_actual_raw, errors="raise").to_numpy(
                        dtype=float
                    )
                    evaluation_metrics = _compute_regression_metrics(
                        y_actual_num, preds_valid
                    )
            except Exception:
                evaluation_metrics = None

    csv_buffer = io.StringIO()
    output_df.to_csv(csv_buffer, index=False)

    return {
        "total_rows": int(len(output_df)),
        "columns": list(output_df.columns),
        "preview": dataframe_to_records(output_df, limit=50),
        "csv_content": csv_buffer.getvalue(),
        "model_name": bundle.get("model_name", "Best Model"),
        "task_type": task_type,
        "has_actual_target": target_column in test_df.columns,
        "evaluation_metrics": evaluation_metrics,
    }
