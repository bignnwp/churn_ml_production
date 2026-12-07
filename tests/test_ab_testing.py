import sqlite3

import pandas as pd

from churn_ml.ab_testing.app import _assignment, create_app


class DummyModel:
    classes_ = [0, 1]

    def predict(self, frame):
        assert "Exited" not in frame.columns
        return [1]

    def predict_proba(self, frame):
        return [[0.2, 0.8]]


def fake_features(raw):
    return pd.DataFrame(
        [
            {
                "Age": raw["Age"],
                "NumOfProducts": raw["NumOfProducts"],
                "Balance": raw["Balance"],
                "BalanceToSalary": raw["Balance"] / (raw["EstimatedSalary"] + 1e-5),
                "ActiveMultiProduct": int(raw["IsActiveMember"] == 1 and raw["NumOfProducts"] >= 2),
                "SegmentFlag": 0,
                "IsActiveMember": raw["IsActiveMember"],
                "Geography": raw["Geography"],
                "Gender": raw["Gender"],
                "AgeGroup": "25-35",
            }
        ]
    )


def sample_payload():
    return {
        "Age": 35,
        "NumOfProducts": 2,
        "Balance": 1000.0,
        "EstimatedSalary": 50000.0,
        "IsActiveMember": 1,
        "Geography": "France",
        "Gender": "Female",
    }


def test_assignment_is_stable():
    assert _assignment("customer-123", 70) == _assignment("customer-123", 70)


def test_predict_and_feedback_and_report(tmp_path):
    db_path = str(tmp_path / "ab.sqlite")
    app = create_app(
        {
            "TESTING": True,
            "DATABASE": db_path,
            "TRAFFIC_A_PERCENT": 100,
            "LOAD_AUTOML_MODEL": False,
        },
        automl_model=DummyModel(),
        production_predictor=lambda raw: {"prediction": 0, "probability": 0.2},
        feature_builder=fake_features,
    )
    client = app.test_client()

    response = client.post(
        "/predict",
        json=sample_payload(),
        headers={"X-User-ID": "customer-123"},
    )
    assert response.status_code == 200
    result = response.get_json()
    assert result["variant"] == "A"
    assert result["prediction"] == 0

    feedback = client.post(
        "/feedback",
        json={"request_id": result["request_id"], "actual": 0},
    )
    assert feedback.status_code == 200

    duplicate_feedback = client.post(
        "/feedback",
        json={"request_id": result["request_id"], "actual": 1},
    )
    assert duplicate_feedback.status_code == 409

    unknown_feedback = client.post(
        "/feedback",
        json={"request_id": "unknown-request-id", "actual": 1},
    )
    assert unknown_feedback.status_code == 404

    report = client.get("/report")
    assert report.status_code == 200
    assert report.get_json()["variants"]["A"]["n"] == 1

    with sqlite3.connect(db_path) as connection:
        count = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    assert count == 1


def test_automl_variant_does_not_send_target(tmp_path):
    db_path = str(tmp_path / "ab.sqlite")
    app = create_app(
        {
            "TESTING": True,
            "DATABASE": db_path,
            "TRAFFIC_A_PERCENT": 0,
            "LOAD_AUTOML_MODEL": False,
        },
        automl_model=DummyModel(),
        production_predictor=lambda raw: {"prediction": 0, "probability": 0.2},
        feature_builder=fake_features,
    )
    response = app.test_client().post(
        "/predict",
        json=sample_payload(),
        headers={"X-User-ID": "customer-456"},
    )
    assert response.status_code == 200
    assert response.get_json()["variant"] == "B"


def test_missing_user_id_is_rejected(tmp_path):
    app = create_app(
        {
            "TESTING": True,
            "DATABASE": str(tmp_path / "ab.sqlite"),
            "LOAD_AUTOML_MODEL": False,
        },
        automl_model=DummyModel(),
        production_predictor=lambda raw: {"prediction": 0, "probability": 0.2},
        feature_builder=fake_features,
    )
    response = app.test_client().post("/predict", json=sample_payload())
    assert response.status_code == 400
