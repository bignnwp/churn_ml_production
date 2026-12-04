"""Daily PSI monitoring and conditional PyCaret retraining for churn."""

from __future__ import annotations

import json
import os
import shlex
from datetime import datetime
from pathlib import Path
from typing import Any

from airflow.decorators import dag, task
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator
from airflow.utils.trigger_rule import TriggerRule

PROJECT_ROOT = Path(os.getenv("CHURN_ML_PROJECT_ROOT", Path(__file__).resolve().parents[2]))
ML_PYTHON = os.getenv("CHURN_ML_PYTHON", "python")
CURRENT_DATA = os.getenv("CHURN_CURRENT_DATA", "data/current/churn_current.csv")
DRIFT_THRESHOLD = os.getenv("CHURN_PSI_THRESHOLD", "0.2")


def _python_command(script: str, *args: str) -> str:
    parts = [shlex.quote(ML_PYTHON), shlex.quote(script)]
    parts.extend(shlex.quote(argument) for argument in args)
    return " ".join(parts)


@dag(
    dag_id="churn_daily_drift_retraining",
    description="Daily PSI check; run PyCaret + MLflow registration only when drift is detected.",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "ml-platform", "retries": 1},
    tags=["churn", "data-drift", "automl", "mlflow"],
)
def churn_daily_drift_retraining() -> Any:
    """Orchestrate the drift → AutoML → Registry Staging workflow."""
    check_data_drift = BashOperator(
        task_id="check_data_drift",
        bash_command=_python_command(
            "scripts/check_data_drift.py",
            "--reference",
            "data/raw/train.csv",
            "--current",
            CURRENT_DATA,
            "--threshold",
            DRIFT_THRESHOLD,
            "--json-stdout",
        ),
        cwd=str(PROJECT_ROOT),
        append_env=True,
        env={
            "PYTHONPATH": str(PROJECT_ROOT / "src"),
            "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
        },
    )

    @task.branch(task_id="route_by_drift")
    def route_by_drift(ti: Any = None) -> str:
        output = ti.xcom_pull(task_ids="check_data_drift") if ti else None
        if not output:
            raise ValueError("Airflow XCom не содержит результат PSI-проверки.")
        result = json.loads(str(output).strip().splitlines()[-1])
        return "retrain_candidate" if result.get("drift_detected") else "no_drift_detected"

    retrain_candidate = BashOperator(
        task_id="retrain_candidate",
        bash_command=_python_command(
            "scripts/retrain_candidate.py",
            "--data",
            CURRENT_DATA,
        ),
        cwd=str(PROJECT_ROOT),
        append_env=True,
        env={
            "PYTHONPATH": str(PROJECT_ROOT / "src"),
            "MLFLOW_TRACKING_URI": os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
        },
    )

    no_drift_detected = EmptyOperator(task_id="no_drift_detected")
    finish = EmptyOperator(
        task_id="finish",
        trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS,
    )

    branch = route_by_drift()
    check_data_drift >> branch
    branch >> [retrain_candidate, no_drift_detected]
    [retrain_candidate, no_drift_detected] >> finish


churn_daily_drift_retraining()
