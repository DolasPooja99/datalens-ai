"""
run_ml — Train and evaluate ML models on any DuckDB table.
Supports linear/logistic regression and random forest (regressor + classifier).
Models are serialised to data/models/ with joblib.
"""

import duckdb
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.utils.multiclass import type_of_target
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error,
    accuracy_score, f1_score, classification_report,
)

MODELS_DIR = Path(__file__).parent.parent.parent / "data" / "models"
MODELS_DIR.mkdir(exist_ok=True)

_MAX_SAMPLE = 200_000  # rows loaded into pandas; larger tables are sampled

_REGRESSION_TYPES = {"linear_regression", "random_forest_regressor"}
_CLASSIFIER_TYPES = {"logistic_regression", "random_forest_classifier"}
ALL_MODEL_TYPES = sorted(_REGRESSION_TYPES | _CLASSIFIER_TYPES)


def train_model(
    table: str,
    target_col: str,
    feature_cols: list,
    model_type: str,
    db_path: str,
    model_name: str = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Train an ML model and return metrics + feature importances.

    Args:
        table:        source table
        target_col:   column to predict
        feature_cols: list of feature column names
        model_type:   one of linear_regression | random_forest_regressor |
                               logistic_regression | random_forest_classifier
        db_path:      path to DuckDB file
        model_name:   filename stem for saved model (auto-generated if None)
        test_size:    fraction of data for test split (default 0.2)
        random_state: seed for reproducibility

    Returns metrics, feature importances, and saved model path.
    """
    if model_type not in ALL_MODEL_TYPES:
        return {"success": False, "error": f"model_type must be one of: {ALL_MODEL_TYPES}"}

    # ── Load data (with sampling for large tables) ────────────────────────────
    try:
        from tools.connector import get_connector
        conn = get_connector(db_path)
        cols_to_load = list({target_col} | set(feature_cols))
        quoted = ", ".join(conn.q(c) for c in cols_to_load)
        total_rows = conn.count_rows(table)
        sample_mod = (
            conn.e_sample(_MAX_SAMPLE, random_state)
            if total_rows > _MAX_SAMPLE else ""
        )
        df = conn.fetchdf(f'SELECT {quoted} FROM {conn.q(table)} {sample_mod}')
        conn.close()
        sampled = total_rows > _MAX_SAMPLE
    except Exception as e:
        return {"success": False, "error": str(e)}

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        return {"success": False, "error": f"Feature columns not found: {missing}"}
    if target_col not in df.columns:
        return {"success": False, "error": f"Target column '{target_col}' not found."}

    df = df.dropna(subset=[target_col])
    is_regression = model_type in _REGRESSION_TYPES

    if is_regression and not pd.api.types.is_numeric_dtype(df[target_col]):
        sample = df[target_col].dropna().iloc[0] if not df[target_col].dropna().empty else "?"
        numeric_candidates = [
            c for c in df.columns
            if c != target_col and pd.api.types.is_numeric_dtype(df[c])
        ]
        suggest = ", ".join(f"'{c}'" for c in numeric_candidates[:4])
        return {
            "success": False,
            "error": (
                f"'{target_col}' contains text values (e.g. '{sample}') and cannot be used "
                f"as a regression target. Regression models predict numbers. "
                f"{'Try one of these numeric columns instead: ' + suggest + '.' if suggest else ''} "
                f"Or switch the model to logistic_regression or random_forest_classifier "
                f"if you want to predict categories."
            ),
        }

    if not is_regression:
        n_classes = df[target_col].nunique()
        if n_classes <= 1:
            return {
                "success": False,
                "error": (
                    f"'{target_col}' has only {n_classes} unique value(s) — "
                    f"a classifier needs at least 2 distinct classes to train."
                ),
            }
        # Reject continuous numeric targets (floats where sklearn type_of_target = "continuous")
        target_kind = type_of_target(df[target_col].dropna().values)
        if target_kind == "continuous":
            cat_candidates = [
                c for c in df.columns
                if c != target_col and not pd.api.types.is_numeric_dtype(df[c])
            ]
            suggest = ", ".join(f"'{c}'" for c in cat_candidates[:4])
            return {
                "success": False,
                "error": (
                    f"'{target_col}' is a continuous numeric column — "
                    f"classification models predict discrete labels, not numbers. "
                    f"{'Try a categorical column instead: ' + suggest + '.' if suggest else ''} "
                    f"Or switch to linear_regression or random_forest_regressor."
                ),
            }

    # ── Encode target ─────────────────────────────────────────────────────────
    target_encoder = None
    if not is_regression and not pd.api.types.is_numeric_dtype(df[target_col]):
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(df[target_col].astype(str))
        classes = list(target_encoder.classes_)
    else:
        y = df[target_col].values
        classes = None

    # ── Encode features ───────────────────────────────────────────────────────
    X_df = df[feature_cols].copy()
    feature_encoders = {}

    # Convert datetime columns to ordinal integers
    for col in X_df.columns:
        if pd.api.types.is_datetime64_any_dtype(X_df[col]):
            X_df[col] = X_df[col].map(lambda x: x.toordinal() if pd.notna(x) else np.nan)

    # Label-encode remaining string columns
    for col in X_df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        X_df[col] = le.fit_transform(X_df[col].fillna("__missing__").astype(str))
        feature_encoders[col] = le

    # Cast everything to float so SimpleImputer gets a uniform dtype
    X_df = X_df.astype(float)

    # Impute remaining nulls
    imputer = SimpleImputer(strategy="mean")
    X = imputer.fit_transform(X_df)

    # ── Train / test split ────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # ── Instantiate and train model ───────────────────────────────────────────
    model_map = {
        "linear_regression": LinearRegression(),
        "random_forest_regressor": RandomForestRegressor(n_estimators=100, random_state=random_state),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "random_forest_classifier": RandomForestClassifier(n_estimators=100, random_state=random_state),
    }
    model = model_map[model_type]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # ── Metrics ───────────────────────────────────────────────────────────────
    if is_regression:
        metrics = {
            "r2_score": round(float(r2_score(y_test, y_pred)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4),
            "mae": round(float(mean_absolute_error(y_test, y_pred)), 4),
        }
    else:
        metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "f1_weighted": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        }
        if classes and len(classes) <= 10:
            # Only include classes actually present in test predictions to avoid sklearn crash
            present_labels = sorted(set(y_test) | set(y_pred))
            present_names = (
                [classes[i] for i in present_labels]
                if target_encoder else [str(l) for l in present_labels]
            )
            try:
                report = classification_report(
                    y_test, y_pred,
                    labels=present_labels,
                    target_names=present_names,
                    output_dict=True,
                    zero_division=0,
                )
                metrics["per_class"] = {
                    cls: {k: round(v, 4) for k, v in vals.items() if k != "support"}
                    for cls, vals in report.items()
                    if cls not in ("accuracy", "macro avg", "weighted avg")
                }
            except Exception:
                pass

    # ── Feature importances ───────────────────────────────────────────────────
    feature_importances = []
    if hasattr(model, "feature_importances_"):
        imps = model.feature_importances_
        feature_importances = sorted(
            [{"feature": col, "importance": round(float(imp), 4)}
             for col, imp in zip(feature_cols, imps)],
            key=lambda x: x["importance"], reverse=True,
        )
    elif hasattr(model, "coef_"):
        coefs = model.coef_.flatten() if model.coef_.ndim > 1 else model.coef_
        # Use first row for multi-class logistic regression
        if model.coef_.ndim > 1:
            coefs = np.abs(model.coef_).mean(axis=0)
        feature_importances = sorted(
            [{"feature": col, "coefficient": round(float(c), 4)}
             for col, c in zip(feature_cols, coefs)],
            key=lambda x: abs(x.get("coefficient", x.get("importance", 0))), reverse=True,
        )

    # ── Persist model ─────────────────────────────────────────────────────────
    stem = model_name or f"{table}_{target_col}_{model_type}"
    safe_stem = "".join(c if c.isalnum() or c in "_-" else "_" for c in stem)
    model_path = MODELS_DIR / f"{safe_stem}.joblib"
    joblib.dump({
        "model": model,
        "imputer": imputer,
        "feature_cols": feature_cols,
        "feature_encoders": feature_encoders,
        "target_encoder": target_encoder,
        "model_type": model_type,
        "target_col": target_col,
    }, str(model_path))

    return {
        "success": True,
        "model_type": model_type,
        "target": target_col,
        "features_used": feature_cols,
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "metrics": metrics,
        "feature_importances": feature_importances[:10],
        "model_saved_as": safe_stem,
        "model_path": str(model_path),
        "classes": classes,
        "total_rows_in_table": total_rows,
        "sampled": sampled,
    }
