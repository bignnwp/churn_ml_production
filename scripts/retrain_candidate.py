"""Train a PyCaret churn candidate and register it in MLflow."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

# Ensure the repository root is importable when this file is run directly.
# ROOT = Path(__file__).resolve().parents[1]
# if str(ROOT) not in sys.path:
# sys.path.insert(0, str(ROOT))
import mlflow
import mlflow.sklearn
import pandas as pd
from pycaret.classification import ClassificationExperiment
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from churn_ml.data import clean_columns
from churn_ml.features import add_features

ROOT = Path(__file__).resolve().parents[1]

TARGET = "Exited"
NUMERIC = [
    "Age",
    "NumOfProducts",
    "Balance",
    "BalanceToSalary",
    "ActiveMultiProduct",
    "SegmentFlag",
]
CATEGORICAL = ["IsActiveMember", "Geography", "Gender", "AgeGroup"]
FEATURES = NUMERIC + CATEGORICAL


def repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Labelled CSV containing Exited.")
    parser.add_argument("--model-name", default="ChurnAutoMLCandidate")
    parser.add_argument("--experiment-name", default="churn-automl-retraining")
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv(
            "MLFLOW_TRACKING_URI",
            "sqlite:///mlflow_automl_216.db",
        ),
    )
    parser.add_argument("--registry-uri", default=os.getenv("MLFLOW_REGISTRY_URI", ""))
    parser.add_argument("--train-size", type=float, default=0.8)
    parser.add_argument("--fold", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="models/candidates")
    parser.add_argument("--report-dir", default="reports/automl")
    args = parser.parse_args()

    if not 0.5 <= args.train_size < 1:
        raise ValueError("--train-size must be >= 0.5 and < 1.")
    if args.fold < 2:
        raise ValueError("--fold must be at least 2.")

    data_path = repo_path(args.data)
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    raw = pd.read_csv(data_path)
    if TARGET not in raw.columns:
        raise ValueError(
            f"'{TARGET}' is required. Unlabelled drift-monitoring data cannot be used for retraining."
        )

    df = add_features(clean_columns(raw))
    missing = sorted(set(FEATURES + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns after feature engineering: {missing}")
    if df[TARGET].isna().any() or df[TARGET].nunique() != 2:
        raise ValueError(f"'{TARGET}' must be complete and contain exactly two classes.")

    df = df[FEATURES + [TARGET]].copy()
    df[TARGET] = df[TARGET].astype(int)

    tracking_uri = args.tracking_uri
    registry_uri = args.registry_uri or tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(registry_uri)
    mlflow.set_experiment(args.experiment_name)

    exp = ClassificationExperiment()
    exp.setup(
        data=df,
        target=TARGET,
        train_size=args.train_size,
        numeric_features=NUMERIC,
        categorical_features=CATEGORICAL,
        fold_strategy="stratifiedkfold",
        fold=args.fold,
        session_id=args.seed,
        n_jobs=1,
        html=False,
        verbose=False,
        log_experiment=True,
        experiment_name=args.experiment_name,
        log_plots=False,
        log_profile=False,
        log_data=False,
    )

    best = exp.compare_models(
        include=["lr", "dt", "rf"],
        sort="F1",
        n_select=1,
        fold=args.fold,
        cross_validation=True,
        turbo=True,
        errors="raise",
        verbose=False,
    )
    cv_results = exp.pull()
    holdout = exp.predict_model(
        best,
        raw_score=True,
        round=8,
        verbose=False,
    )

    required = {"prediction_label", "prediction_score_1"}
    if not required.issubset(holdout.columns):
        raise RuntimeError(
            f"Missing prediction columns: " f"{sorted(required - set(holdout.columns))}"
        )

    y_true = exp.get_config("y_test")
    y_pred = holdout["prediction_label"]
    y_score = holdout["prediction_score_1"]
    metrics = {
        "holdout_accuracy": float(accuracy_score(y_true, y_pred)),
        "holdout_precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "holdout_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "holdout_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "holdout_roc_auc": float(roc_auc_score(y_true, y_score)),
    }

    finalized = exp.finalize_model(best)
    output_dir = repo_path(args.output_dir)
    report_dir = repo_path(args.report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model_name)
    model_prefix = output_dir / f"{safe_name}_candidate"
    _, saved_path = exp.save_model(finalized, str(model_prefix), verbose=False)

    report = {
        "data_path": str(data_path),
        "rows": int(len(df)),
        "target": TARGET,
        "features": FEATURES,
        "class_distribution": {
            str(k): float(v)
            for k, v in df[TARGET].value_counts(normalize=True).sort_index().items()
        },
        "train_size": args.train_size,
        "fold": args.fold,
        "seed": args.seed,
        "model_name": args.model_name,
        "saved_model_path": str(saved_path),
        "metrics": metrics,
    }
    report_path = report_dir / f"{safe_name}_metrics.json"
    cv_path = report_dir / f"{safe_name}_cv_results.csv"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    cv_results.to_csv(cv_path, index=False)

    with mlflow.start_run(
        run_name=f"{safe_name}-candidate-registration",
        nested=True,
    ):
        mlflow.log_params(
            {
                "data_path": str(data_path),
                "rows": len(df),
                "target": TARGET,
                "train_size": args.train_size,
                "fold": args.fold,
                "seed": args.seed,
                "selected_by": "F1",
                "candidate_set": "lr,dt,rf",
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(report_path), artifact_path="reports")
        mlflow.log_artifact(str(cv_path), artifact_path="reports")
        mlflow.sklearn.log_model(
            sk_model=finalized,
            artifact_path="model",
            registered_model_name=args.model_name,
        )

    print("\nAutoML candidate training completed.")
    print(f"Registered model: {args.model_name}")
    print(f"Saved PyCaret model: {saved_path}")
    print(f"Metrics report: {report_path}")
    print(f"CV results: {cv_path}")
    print("\nHoldout metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
