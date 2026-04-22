from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .model import get_model


def _split_features_target(df: pd.DataFrame, target_col: str):
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' was not found in dataset columns.")

    x = df.drop(columns=[target_col])
    y = df[target_col]
    return x, y


def _build_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric_features = x.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = x.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def _evaluate_predictions(y_test, y_pred, y_score=None):
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
    }

    if y_score is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_test, y_score))

    cm = confusion_matrix(y_test, y_pred)
    if cm.shape == (2, 2):
        metrics["tn"] = int(cm[0, 0])
        metrics["fp"] = int(cm[0, 1])
        metrics["fn"] = int(cm[1, 0])
        metrics["tp"] = int(cm[1, 1])

    return metrics


def train_and_evaluate(
    df: pd.DataFrame,
    target_col: str,
    model_name: str,
    test_size: float,
    random_state: int,
    output_dir: str,
):
    x, y = _split_features_target(df, target_col)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    model = get_model(model_name)
    preprocessor = _build_preprocessor(x_train)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    y_prob = None
    if hasattr(pipeline, "predict_proba"):
        y_prob = pipeline.predict_proba(x_test)[:, 1]

    metrics = _evaluate_predictions(y_test, y_pred, y_prob)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    model_path = output_path / "model.joblib"
    metrics_path = output_path / "metrics.json"

    try:
        import joblib

        joblib.dump(pipeline, model_path)
    except ImportError as exc:
        raise RuntimeError(
            "joblib is required to save model artifacts. Install dependencies first."
        ) from exc

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return metrics, str(model_path), str(metrics_path)


def train_and_evaluate_many(
    df: pd.DataFrame,
    target_col: str,
    model_names: list[str],
    test_size: float,
    random_state: int,
    output_dir: str,
):
    x, y = _split_features_target(df, target_col)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results = []
    saved_models = {}

    for model_name in model_names:
        model = get_model(model_name)
        preprocessor = _build_preprocessor(x_train)

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )

        pipeline.fit(x_train, y_train)
        y_pred = pipeline.predict(x_test)
        y_prob = None
        if hasattr(pipeline, "predict_proba"):
            y_prob = pipeline.predict_proba(x_test)[:, 1]

        metrics = _evaluate_predictions(y_test, y_pred, y_prob)
        metrics["model"] = model_name
        results.append(metrics)

        model_path = output_path / f"{model_name}.joblib"
        try:
            import joblib

            joblib.dump(pipeline, model_path)
            saved_models[model_name] = str(model_path)
        except ImportError as exc:
            raise RuntimeError(
                "joblib is required to save model artifacts. Install dependencies first."
            ) from exc

    results_df = pd.DataFrame(results).sort_values(by="f1", ascending=False).reset_index(drop=True)
    summary_path = output_path / "model_comparison.csv"
    results_df.to_csv(summary_path, index=False)

    return results_df, saved_models, str(summary_path)
