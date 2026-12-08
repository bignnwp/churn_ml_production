"""Flask A/B router for the churn prediction project.

Production predictions are delegated to the existing FastAPI service.
The AutoML candidate is loaded from MLflow in the isolated churn-automl
environment. The router stores assignments, predictions and delayed labels
in SQLite.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from flask import Flask, jsonify, request
from flask.typing import ResponseReturnValue
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

RAW_FEATURES = [
    "Age",
    "NumOfProducts",
    "Balance",
    "EstimatedSalary",
    "IsActiveMember",
    "Geography",
    "Gender",
]

AUTOML_FEATURES = [
    "Age",
    "NumOfProducts",
    "Balance",
    "BalanceToSalary",
    "ActiveMultiProduct",
    "SegmentFlag",
    "IsActiveMember",
    "Geography",
    "Gender",
    "AgeGroup",
]


def _connect(db_path: str) -> sqlite3.Connection:
    connection = sqlite3.connect(db_path, timeout=30)
    connection.row_factory = sqlite3.Row
    return connection


def _init_db(db_path: str) -> None:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    with _connect(db_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                request_id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                variant TEXT NOT NULL,
                prediction INTEGER NOT NULL,
                probability REAL NOT NULL,
                actual INTEGER,
                created_at REAL NOT NULL,
                feedback_at REAL
            )
            """
        )

        # Add new columns to an existing database without deleting data.
        existing_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(predictions)").fetchall()
        }

        new_columns = {
            "model_name": "TEXT",
            "model_version": "TEXT",
            "input_features": "TEXT",
            "latency_ms": "REAL",
        }

        for column_name, column_type in new_columns.items():
            if column_name not in existing_columns:
                connection.execute(
                    f"ALTER TABLE predictions " f"ADD COLUMN {column_name} {column_type}"
                )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_predictions_user
            ON predictions(user_id, created_at)
            """
        )


def _assignment(user_id: str, traffic_a: int) -> str:
    """Stable assignment: the same user_id always receives the same variant."""
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    return "A" if bucket < traffic_a else "B"


def _validate_payload(
    payload: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(payload, dict):
        return None, "JSON body must be an object."

    missing = [field for field in RAW_FEATURES if field not in payload]
    if missing:
        return None, f"Missing required fields: {', '.join(missing)}"

    try:
        cleaned: dict[str, Any] = {
            "Age": float(payload["Age"]),
            "NumOfProducts": int(payload["NumOfProducts"]),
            "Balance": float(payload["Balance"]),
            "EstimatedSalary": float(payload["EstimatedSalary"]),
            "IsActiveMember": int(payload["IsActiveMember"]),
            "Geography": str(payload["Geography"]),
            "Gender": str(payload["Gender"]),
        }
    except (TypeError, ValueError):
        return None, "Numeric fields have invalid values."

    if cleaned["NumOfProducts"] < 1:
        return None, "NumOfProducts must be at least 1."

    if cleaned["IsActiveMember"] not in (0, 1):
        return None, "IsActiveMember must be 0 or 1."

    if cleaned["Geography"] not in {"France", "Germany", "Spain"}:
        return None, "Geography must be France, Germany or Spain."

    if cleaned["Gender"] not in {"Male", "Female"}:
        return None, "Gender must be Male or Female."

    if cleaned["Age"] <= 0 or cleaned["Balance"] < 0 or cleaned["EstimatedSalary"] < 0:
        return (
            None,
            "Age must be positive; Balance and EstimatedSalary cannot be negative.",
        )

    return cleaned, None


def _default_automl_loader() -> tuple[Any, str, str]:
    """Load a registered MLflow model and return its actual metadata."""
    import mlflow
    from mlflow.tracking import MlflowClient

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        "sqlite:///mlflow_automl_216.db",
    )
    model_uri = os.getenv(
        "MLFLOW_MODEL_URI",
        "models:/ChurnAutoMLCandidate/Staging",
    )

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)

    if not model_uri.startswith("models:/"):
        raise ValueError("MLFLOW_MODEL_URI must use the models:/ registry URI.")

    model_path = model_uri.removeprefix("models:/")

    try:
        model_name, version_or_stage = model_path.rsplit("/", 1)
    except ValueError as exc:
        raise ValueError(f"Invalid MLflow model URI: {model_uri}") from exc

    if not model_name or not version_or_stage:
        raise ValueError(f"Invalid MLflow model URI: {model_uri}")

    client = MlflowClient(
        tracking_uri=tracking_uri,
        registry_uri=tracking_uri,
    )

    if version_or_stage.isdigit():
        model_version = client.get_model_version(
            name=model_name,
            version=version_or_stage,
        )
    else:
        versions = client.get_latest_versions(
            name=model_name,
            stages=[version_or_stage],
        )

        if not versions:
            raise RuntimeError(
                f"No version found for model {model_name!r} " f"in stage {version_or_stage!r}."
            )

        model_version = versions[0]

    loaded_model = mlflow.sklearn.load_model(model_uri)

    return (
        loaded_model,
        model_name,
        str(model_version.version),
    )


def _default_feature_builder(raw: dict[str, Any]) -> pd.DataFrame:
    from churn_ml.data import clean_columns
    from churn_ml.features import add_features

    frame = pd.DataFrame([raw])
    engineered = add_features(clean_columns(frame))
    return engineered[AUTOML_FEATURES]


def create_app(
    config: dict[str, Any] | None = None,
    *,
    automl_model: Any | None = None,
    production_predictor: (Callable[[dict[str, Any]], dict[str, Any]] | None) = None,
    feature_builder: (Callable[[dict[str, Any]], pd.DataFrame] | None) = None,
) -> Flask:
    """Create the Flask app.

    Injection points make tests independent of Docker, FastAPI and MLflow.
    """
    app = Flask(__name__)

    app.config.update(
        DATABASE=os.getenv(
            "AB_TESTING_DB",
            "data/ab_testing.sqlite",
        ),
        PRODUCTION_API_URL=os.getenv(
            "PRODUCTION_API_URL",
            "http://localhost:8000/predict",
        ),
        TRAFFIC_A_PERCENT=70,
        REQUEST_TIMEOUT=10,
        PRODUCTION_MODEL_NAME=os.getenv(
            "PRODUCTION_MODEL_NAME",
            "ChurnProductionRandomForest",
        ),
        PRODUCTION_MODEL_VERSION=os.getenv(
            "PRODUCTION_MODEL_VERSION",
            "unversioned",
        ),
        AUTOML_MODEL_NAME=os.getenv(
            "MLFLOW_MODEL_NAME",
            "ChurnAutoMLCandidate",
        ),
        AUTOML_MODEL_VERSION=os.getenv(
            "MLFLOW_MODEL_VERSION",
            "1",
        ),
    )

    if config:
        app.config.update(config)

    _init_db(app.config["DATABASE"])

    # Initial metadata is used for injected models and as a fallback.
    model = automl_model
    automl_model_name = str(app.config["AUTOML_MODEL_NAME"])
    automl_model_version = str(app.config["AUTOML_MODEL_VERSION"])

    if model is None and app.config.get("LOAD_AUTOML_MODEL", True):
        try:
            (
                model,
                automl_model_name,
                automl_model_version,
            ) = _default_automl_loader()

            app.config.pop("AUTOML_LOAD_ERROR", None)

        except Exception as exc:
            app.config["AUTOML_LOAD_ERROR"] = str(exc)

    build_features = feature_builder or _default_feature_builder

    def call_production(raw: dict[str, Any]) -> dict[str, Any]:
        if production_predictor is not None:
            return production_predictor(raw)

        response = requests.post(
            app.config["PRODUCTION_API_URL"],
            json=raw,
            timeout=app.config["REQUEST_TIMEOUT"],
        )
        response.raise_for_status()
        return response.json()

    def call_automl(raw: dict[str, Any]) -> dict[str, Any]:
        if model is None:
            raise RuntimeError(
                app.config.get(
                    "AUTOML_LOAD_ERROR",
                    "AutoML model is not loaded.",
                )
            )

        features = build_features(raw)

        prediction = int(model.predict(features)[0])
        probabilities = model.predict_proba(features)[0]

        classes = list(getattr(model, "classes_", [0, 1]))
        positive_index = classes.index(1) if 1 in classes else -1

        probability = float(probabilities[positive_index])

        return {
            "prediction": prediction,
            "probability": probability,
        }

    @app.get("/health")
    def health() -> ResponseReturnValue:
        return jsonify(
            status="ok",
            automl_loaded=model is not None,
            automl_error=app.config.get("AUTOML_LOAD_ERROR"),
            automl_model_name=automl_model_name,
            automl_model_version=automl_model_version,
            production_api=app.config["PRODUCTION_API_URL"],
        )

    @app.get("/config")
    def get_config() -> ResponseReturnValue:
        traffic_a = int(app.config["TRAFFIC_A_PERCENT"])

        return jsonify(
            traffic_a_percent=traffic_a,
            traffic_b_percent=100 - traffic_a,
            assignment="stable hash of user_id",
        )

    @app.post("/predict")
    def predict() -> ResponseReturnValue:
        payload, error = _validate_payload(request.get_json(silent=True))

        if error:
            return jsonify(error=error), 400

        if payload is None:
            return jsonify(error="Invalid payload."), 400

        request_body = request.get_json(silent=True) or {}

        user_id = request.headers.get("X-User-ID") or (request_body.get("user_id"))

        if not user_id or not isinstance(user_id, str) or not user_id.strip():
            return (
                jsonify(error="Provide X-User-ID header or user_id in JSON."),
                400,
            )

        user_id = user_id.strip()

        traffic_a = int(app.config["TRAFFIC_A_PERCENT"])

        if not 0 <= traffic_a <= 100:
            return (
                jsonify(error="TRAFFIC_A_PERCENT must be between 0 and 100."),
                500,
            )

        variant = _assignment(user_id, traffic_a)
        started = time.perf_counter()

        try:
            if variant == "A":
                result = call_production(payload)
                model_name = app.config["PRODUCTION_MODEL_NAME"]
                model_version = app.config["PRODUCTION_MODEL_VERSION"]
            else:
                result = call_automl(payload)
                model_name = automl_model_name
                model_version = automl_model_version

            prediction = int(result["prediction"])
            probability = float(result["probability"])

        except Exception as exc:
            return (
                jsonify(
                    error="Prediction failed.",
                    details=str(exc),
                ),
                502,
            )

        if prediction not in (0, 1) or not 0.0 <= probability <= 1.0:
            return (
                jsonify(error="Model returned an invalid prediction."),
                502,
            )

        request_id = str(uuid.uuid4())

        elapsed_ms = (time.perf_counter() - started) * 1000
        latency_ms = round(elapsed_ms, 3)

        input_features = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
        )

        with _connect(app.config["DATABASE"]) as connection:
            connection.execute(
                """
                INSERT INTO predictions (
                    request_id,
                    user_id,
                    variant,
                    prediction,
                    probability,
                    created_at,
                    model_name,
                    model_version,
                    input_features,
                    latency_ms
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    user_id,
                    variant,
                    prediction,
                    probability,
                    time.time(),
                    model_name,
                    model_version,
                    input_features,
                    latency_ms,
                ),
            )

        return jsonify(
            request_id=request_id,
            user_id=user_id,
            variant=variant,
            prediction=prediction,
            probability=probability,
            latency_ms=latency_ms,
            model_name=model_name,
            model_version=model_version,
        )

    @app.post("/feedback")
    def feedback() -> ResponseReturnValue:
        body = request.get_json(silent=True) or {}

        request_id = body.get("request_id")
        actual = body.get("actual")

        if not request_id or actual not in (0, 1):
            return (
                jsonify(error="request_id and actual (0 or 1) are required."),
                400,
            )

        with _connect(app.config["DATABASE"]) as connection:
            cursor = connection.execute(
                """
                UPDATE predictions
                SET actual = ?, feedback_at = ?
                WHERE request_id = ? AND actual IS NULL
                """,
                (
                    int(actual),
                    time.time(),
                    str(request_id),
                ),
            )

            if cursor.rowcount == 0:
                existing = connection.execute(
                    """
                    SELECT actual
                    FROM predictions
                    WHERE request_id = ?
                    """,
                    (str(request_id),),
                ).fetchone()

                if existing is None:
                    return jsonify(error="Unknown request_id."), 404

                return (
                    jsonify(error="Feedback already submitted."),
                    409,
                )

        return jsonify(
            status="feedback_saved",
            request_id=request_id,
        )

    @app.get("/report")
    def report() -> ResponseReturnValue:
        with _connect(app.config["DATABASE"]) as connection:
            rows = connection.execute(
                """
                SELECT variant, prediction, probability, actual
                FROM predictions
                WHERE actual IS NOT NULL
                ORDER BY created_at
                """
            ).fetchall()

        output: dict[str, Any] = {
            "variants": {},
            "statistical_tests": {},
        }

        groups: dict[str, list[sqlite3.Row]] = {
            "A": [],
            "B": [],
        }

        for row in rows:
            groups[row["variant"]].append(row)

        for variant, group in groups.items():
            if not group:
                output["variants"][variant] = {"n": 0}
                continue

            y_true = [int(row["actual"]) for row in group]
            y_pred = [int(row["prediction"]) for row in group]
            y_score = [float(row["probability"]) for row in group]

            metrics: dict[str, Any] = {
                "n": len(group),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(
                    precision_score(
                        y_true,
                        y_pred,
                        zero_division=0,
                    )
                ),
                "recall": float(
                    recall_score(
                        y_true,
                        y_pred,
                        zero_division=0,
                    )
                ),
                "f1": float(
                    f1_score(
                        y_true,
                        y_pred,
                        zero_division=0,
                    )
                ),
                "confusion_matrix": confusion_matrix(
                    y_true,
                    y_pred,
                    labels=[0, 1],
                ).tolist(),
            }

            metrics["roc_auc"] = (
                float(roc_auc_score(y_true, y_score)) if len(set(y_true)) == 2 else None
            )

            output["variants"][variant] = metrics

        # Compare proportions of correct classifications
        # with a 2x2 chi-square test.
        correct_a = sum(int(row["prediction"] == row["actual"]) for row in groups["A"])
        correct_b = sum(int(row["prediction"] == row["actual"]) for row in groups["B"])

        n_a = len(groups["A"])
        n_b = len(groups["B"])

        if n_a and n_b:
            table = [
                [correct_a, n_a - correct_a],
                [correct_b, n_b - correct_b],
            ]

            if all(sum(row) > 0 for row in table) and all(
                sum(table[i][j] for i in range(2)) > 0 for j in range(2)
            ):
                chi2, p_value, _, _ = chi2_contingency(table)

                output["statistical_tests"]["accuracy_chi2"] = {
                    "statistic": float(chi2),
                    "p_value": float(p_value),
                }

            probs_a = [float(row["probability"]) for row in groups["A"]]
            probs_b = [float(row["probability"]) for row in groups["B"]]

            if len(probs_a) >= 2 and len(probs_b) >= 2:
                statistic, p_value = ttest_ind(
                    probs_a,
                    probs_b,
                    equal_var=False,
                    nan_policy="omit",
                )

                output["statistical_tests"]["probability_welch_t_test"] = {
                    "statistic": float(statistic),
                    "p_value": float(p_value),
                }

        output["labeled_predictions"] = len(rows)

        return jsonify(output)

    @app.post("/admin/traffic")
    def update_traffic() -> ResponseReturnValue:
        body = request.get_json(silent=True) or {}
        value = body.get("variant_a_percent")

        if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 100:
            return (
                jsonify(error=("variant_a_percent must be an integer " "from 0 to 100.")),
                400,
            )

        app.config["TRAFFIC_A_PERCENT"] = value

        return jsonify(
            traffic_a_percent=value,
            traffic_b_percent=100 - value,
        )

    @app.post("/admin/reload")
    def reload_automl() -> ResponseReturnValue:
        nonlocal model
        nonlocal automl_model_name
        nonlocal automl_model_version

        try:
            (
                new_model,
                new_model_name,
                new_model_version,
            ) = _default_automl_loader()

            # Update the model and its metadata only after
            # the new model has been loaded successfully.
            model = new_model
            automl_model_name = new_model_name
            automl_model_version = new_model_version

            app.config.pop("AUTOML_LOAD_ERROR", None)

        except Exception as exc:
            app.config["AUTOML_LOAD_ERROR"] = str(exc)

            return (
                jsonify(
                    error="AutoML reload failed.",
                    details=str(exc),
                ),
                503,
            )

        return jsonify(
            status="automl_reloaded",
            model_name=automl_model_name,
            model_version=automl_model_version,
        )

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
    )
