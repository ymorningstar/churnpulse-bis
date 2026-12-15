"""T-learner uplift estimation and randomised-experiment evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .schema import FEATURES

UPLIFT_PARAMS: dict[str, Any] = {"alpha": 2.0, "max_iter": 2000}
INTERACTIONS: tuple[str, ...] = (
    "treatment",
    "treatment_x_engagement",
    "treatment_x_tenure",
)


def _pipeline() -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", LogisticRegression(**UPLIFT_PARAMS)),
        ]
    )


def _design(features: pd.DataFrame, treatment: np.ndarray) -> pd.DataFrame:
    design = features.loc[:, list(FEATURES)].copy()
    design["treatment"] = treatment
    design["treatment_x_engagement"] = features["engagement"].to_numpy() * treatment
    design["treatment_x_tenure"] = features["tenure_months"].to_numpy() * treatment
    return design


@dataclass
class UpliftBundle:
    model: Pipeline
    features: tuple[str, ...]
    metadata: dict[str, Any]


def _qini(
    uplift: np.ndarray, treatment: np.ndarray, retained: np.ndarray
) -> tuple[float, float]:
    order = np.argsort(uplift)[::-1]
    treated_success = np.cumsum(retained[order] * treatment[order])
    control_success = np.cumsum(retained[order] * (1 - treatment[order]))
    treated_count = np.cumsum(treatment[order])
    control_count = np.cumsum(1 - treatment[order])
    valid = control_count > 0
    if not valid.any():
        return 0.0, 0.0
    qini = treated_success[valid] - control_success[valid] * (
        treated_count[valid] / control_count[valid]
    )
    final = float(qini[-1])
    if final <= 0:
        return 0.0, 0.0
    normalized = float(np.mean(qini / final))
    return round(normalized, 6), round(normalized - 0.5, 6)


def _observed_difference(
    mask: np.ndarray, treatment: np.ndarray, retained: np.ndarray
) -> float | None:
    treated = retained[mask & (treatment == 1)]
    control = retained[mask & (treatment == 0)]
    if len(treated) == 0 or len(control) == 0:
        return None
    return round(float(treated.mean() - control.mean()), 6)


def evaluate_uplift(
    uplift: np.ndarray, treatment: np.ndarray, retained: np.ndarray
) -> dict[str, Any]:
    qini_auc, qini_coefficient = _qini(uplift, treatment, retained)
    order = np.argsort(uplift)[::-1]
    deciles: list[dict[str, Any]] = []
    boundaries = np.linspace(0, len(order), 11, dtype=int)
    for index in range(10):
        selected = order[boundaries[index] : boundaries[index + 1]]
        if len(selected) == 0:
            continue
        mask = np.zeros(len(uplift), dtype=bool)
        mask[selected] = True
        deciles.append(
            {
                "decile": index + 1,
                "rows": int(mask.sum()),
                "predicted_uplift": round(float(uplift[mask].mean()), 6),
                "observed_uplift": _observed_difference(mask, treatment, retained),
            }
        )
    top_size = max(1, round(0.3 * len(order)))
    top_mask = np.zeros(len(uplift), dtype=bool)
    top_mask[order[:top_size]] = True
    return {
        "qini_auc": qini_auc,
        "qini_coefficient": qini_coefficient,
        "overall_uplift": _observed_difference(
            np.ones(len(uplift), dtype=bool), treatment, retained
        ),
        "top_30pct_uplift": _observed_difference(top_mask, treatment, retained),
        "deciles": deciles,
        "treated": int(treatment.sum()),
        "control": int((1 - treatment).sum()),
    }


def train_uplift(
    features: pd.DataFrame,
    retained: np.ndarray,
    treatment: np.ndarray,
    seed: int = 7,
) -> tuple[UpliftBundle, dict[str, Any]]:
    missing = [column for column in FEATURES if column not in features.columns]
    if missing:
        raise ValueError(f"missing feature columns: {', '.join(missing)}")
    features = features.loc[:, list(FEATURES)]
    retained = np.asarray(retained, dtype=int)
    treatment = np.asarray(treatment, dtype=int)
    if np.unique(treatment).size < 2:
        raise ValueError("experiment needs both treated and control rows")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(features))
    train_end = int(0.6 * len(features))
    calibration_end = int(0.8 * len(features))
    train_index = order[:train_end]
    calibration_index = order[train_end:calibration_end]
    test_index = order[calibration_end:]
    X_train, X_test = features.iloc[train_index], features.iloc[test_index]
    t_train, t_test = treatment[train_index], treatment[test_index]
    y_train, y_test = retained[train_index], retained[test_index]
    if (
        np.unique(t_train).size < 2
        or np.unique(t_test).size < 2
        or np.unique(treatment[calibration_index]).size < 2
    ):
        raise ValueError("experiment split lost one of the arms")

    model = _pipeline()
    model.fit(_design(X_train, t_train), y_train)
    calibration_features = features.iloc[calibration_index]
    calibration_treatment = treatment[calibration_index]
    calibration_retained = retained[calibration_index]
    raw_calibration = (
        model.predict_proba(_design(calibration_features, np.ones(len(calibration_features))))[:, 1]
        - model.predict_proba(_design(calibration_features, np.zeros(len(calibration_features))))[:, 1]
    )
    observed_calibration = _observed_difference(
        np.ones(len(calibration_index), dtype=bool),
        calibration_treatment,
        calibration_retained,
    )
    predicted_mean = float(raw_calibration.mean())
    if observed_calibration is not None and predicted_mean > 0:
        uplift_scale = float(np.clip(observed_calibration / predicted_mean, 0.1, 3.0))
    else:
        uplift_scale = 1.0
    raw_predicted = (
        model.predict_proba(_design(X_test, np.ones(len(X_test))))[:, 1]
        - model.predict_proba(_design(X_test, np.zeros(len(X_test))))[:, 1]
    )
    predicted = raw_predicted * uplift_scale
    evaluation = evaluate_uplift(predicted, t_test, y_test)
    metadata: dict[str, Any] = {
        "features": list(FEATURES),
        "params": dict(UPLIFT_PARAMS),
        "model": "s-learner logistic with treatment interactions",
        "seed": seed,
        "train_rows": int(len(train_index)),
        "calibration_rows": int(len(calibration_index)),
        "test_rows": int(len(test_index)),
        "uplift_scale": uplift_scale,
        "calibration": {
            "observed_uplift": observed_calibration,
            "mean_raw_prediction": round(predicted_mean, 6),
        },
        "evaluation": evaluation,
        "created_at": datetime.now(UTC).isoformat(),
    }
    return UpliftBundle(model, FEATURES, metadata), evaluation


def predict_uplift(bundle: UpliftBundle, features: pd.DataFrame) -> np.ndarray:
    missing = [column for column in bundle.features if column not in features.columns]
    if missing:
        raise ValueError(f"missing feature columns: {', '.join(missing)}")
    subset = features.loc[:, list(bundle.features)]
    if not np.isfinite(subset.to_numpy()).all():
        raise ValueError("features contain non-finite values")
    treated = bundle.model.predict_proba(_design(subset, np.ones(len(subset))))[:, 1]
    control = bundle.model.predict_proba(_design(subset, np.zeros(len(subset))))[:, 1]
    scale = float(bundle.metadata.get("uplift_scale", 1.0))
    return np.asarray((treated - control) * scale, dtype=float)


def uplift_metadata_path(path: Path | str) -> Path:
    target = Path(path)
    return target.with_name(f"{target.name}.meta.json")


def save_uplift(bundle: UpliftBundle, path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target)
    uplift_metadata_path(target).write_text(
        json.dumps(bundle.metadata, indent=2) + "\n", encoding="utf-8"
    )
    return target


def load_uplift(path: Path | str) -> UpliftBundle:
    target = Path(path)
    if not target.exists():
        raise ValueError(f"uplift model not found: {target}")
    bundle = joblib.load(target)
    if not isinstance(bundle, UpliftBundle):
        raise ValueError("model file does not contain an uplift bundle")
    return bundle
