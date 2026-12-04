from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from churn_ml.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402
from churn_ml.data import clean_columns, load_data  # noqa: E402
from churn_ml.features import add_features  # noqa: E402

FEATURE_COLUMNS = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
MISSING_TOKEN = "__MISSING_VALUE__"


def _project_path(value: str) -> Path:
    """Resolve relative paths from the repository root, not the shell location."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _prepare_features(path: Path) -> pd.DataFrame:
    """Load raw churn data and apply the exact production feature engineering."""
    frame = clean_columns(load_data(path))
    frame = add_features(frame)

    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            f"Dataset {path} is missing required model features after feature engineering: {missing}"
        )

    if frame.empty:
        raise ValueError(f"Dataset contains no rows: {path}")

    return frame.loc[:, FEATURE_COLUMNS].copy()


def _numeric_tokens(
    reference: pd.Series,
    current: pd.Series,
    bins: int,
) -> tuple[pd.Series, pd.Series]:
    """Bin both samples using quantile boundaries calculated on reference data."""
    reference_values = pd.to_numeric(reference, errors="coerce")
    current_values = pd.to_numeric(current, errors="coerce")
    reference_non_missing = reference_values.dropna().to_numpy(dtype=float)

    if reference_non_missing.size == 0:
        raise ValueError("A numeric reference feature contains only missing values.")

    quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    cut_points = np.unique(np.quantile(reference_non_missing, quantiles))

    # With a constant reference feature, create a narrow middle interval so
    # values moving either below or above the reference value are detectable.
    if np.unique(reference_non_missing).size == 1:
        center = float(reference_non_missing[0])
        tolerance = max(abs(center) * 1e-9, 1e-9)
        cut_points = np.array([center - tolerance, center + tolerance])

    boundaries = np.concatenate(([-np.inf], cut_points, [np.inf]))

    def to_tokens(values: pd.Series) -> pd.Series:
        categorized = pd.cut(
            values,
            bins=boundaries,
            labels=False,
            include_lowest=True,
        )
        return categorized.map(
            lambda value: MISSING_TOKEN if pd.isna(value) else f"bin_{int(value)}"
        ).astype(str)

    return to_tokens(reference_values), to_tokens(current_values)


def _categorical_tokens(
    reference: pd.Series,
    current: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Normalize categorical values and retain unseen categories in the PSI."""
    reference_tokens = reference.astype("string").fillna(MISSING_TOKEN).astype(str)
    current_tokens = current.astype("string").fillna(MISSING_TOKEN).astype(str)
    return reference_tokens, current_tokens


def _calculate_psi(
    reference_tokens: pd.Series,
    current_tokens: pd.Series,
    smoothing: float = 1e-6,
) -> float:
    """Calculate Population Stability Index with small-count smoothing."""
    categories = sorted(set(reference_tokens.unique()) | set(current_tokens.unique()))
    if not categories:
        return 0.0

    reference_counts = (
        reference_tokens.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    )
    current_counts = (
        current_tokens.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=float)
    )

    category_count = len(categories)
    reference_pct = (reference_counts + smoothing) / (
        len(reference_tokens) + smoothing * category_count
    )
    current_pct = (current_counts + smoothing) / (len(current_tokens) + smoothing * category_count)

    psi = np.sum((current_pct - reference_pct) * np.log(current_pct / reference_pct))
    return float(psi)


def build_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    threshold: float,
    bins: int,
    reference_path: Path,
    current_path: Path,
) -> dict[str, Any]:
    """Compare model input features and build a JSON-serializable report."""
    if bins < 2:
        raise ValueError("The number of numeric bins must be at least 2.")
    if threshold <= 0:
        raise ValueError("The PSI threshold must be greater than 0.")

    feature_results: list[dict[str, Any]] = []
    numeric_features = set(NUMERIC_FEATURES)

    for feature in FEATURE_COLUMNS:
        if feature in numeric_features:
            reference_tokens, current_tokens = _numeric_tokens(
                reference[feature], current[feature], bins
            )
        else:
            reference_tokens, current_tokens = _categorical_tokens(
                reference[feature], current[feature]
            )

        psi = _calculate_psi(reference_tokens, current_tokens)
        feature_results.append(
            {
                "feature": feature,
                "psi": round(psi, 6),
                "reference_missing_pct": round(float(reference[feature].isna().mean()), 6),
                "current_missing_pct": round(float(current[feature].isna().mean()), 6),
                "drift_detected": psi > threshold,
            }
        )

    feature_results.sort(key=lambda item: item["psi"], reverse=True)
    max_psi = max((item["psi"] for item in feature_results), default=0.0)

    return {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "reference_path": str(reference_path),
        "current_path": str(current_path),
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "threshold": float(threshold),
        "max_psi": float(max_psi),
        "drift_detected": any(item["drift_detected"] for item in feature_results),
        "drifted_features": [item["feature"] for item in feature_results if item["drift_detected"]],
        "features": feature_results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check churn model input data drift using PSI.")
    parser.add_argument("--reference", required=True, help="Reference training CSV.")
    parser.add_argument("--current", required=True, help="Current production batch CSV.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.2,
        help="Per-feature PSI threshold; default: 0.2.",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=10,
        help="Number of quantile bins for numeric features; default: 10.",
    )
    parser.add_argument(
        "--report",
        default="reports/data_drift/drift_report.json",
        help="Path to write the JSON report.",
    )
    parser.add_argument(
        "--json-stdout",
        action="store_true",
        help="Print only a single-line JSON report (for Airflow XCom).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reference_path = _project_path(args.reference)
    current_path = _project_path(args.current)
    report_path = _project_path(args.report)

    reference = _prepare_features(reference_path)
    current = _prepare_features(current_path)
    report = build_drift_report(
        reference,
        current,
        threshold=args.threshold,
        bins=args.bins,
        reference_path=reference_path,
        current_path=current_path,
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if args.json_stdout:
        # Airflow's branch task reads the final stdout line as JSON.
        print(json.dumps(report, ensure_ascii=False, separators=(",", ":")))
        return

    print(f"Reference rows: {report['reference_rows']}")
    print(f"Current rows:   {report['current_rows']}")
    print(f"Maximum PSI:    {report['max_psi']:.6f}")
    print(f"Threshold:      {report['threshold']:.6f}")
    print(f"Drift detected: {report['drift_detected']}")
    print(f"Drifted features: {', '.join(report['drifted_features']) or 'none'}")
    print(f"Report saved:   {report_path}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"Data drift check failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
