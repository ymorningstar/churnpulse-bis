"""Cross-fitted S-learner uplift estimation on a randomised offer experiment."""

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


def uplift_effect(model: Pipeline, features: pd.DataFrame) -> np.ndarray:
    treated = model.predict_proba(_design(features, np.ones(len(features))))[:, 1]
    control = model.predict_proba(_design(features, np.zeros(len(features))))[:, 1]
    return np.asarray(treated - control, dtype=float)


def _qini(
    uplift: np.ndarray, treatment: np.ndarray, retained: np.ndarray
) -> tuple[float, float]:
    order = np.argsort(uplift)[::-1]
    treated_success = np.cumsum(retained[order] * treatment[order])
    control_success = np.cumsum(retained[order] * (1 - treatment[order]))
    treated_count = np.cumsum(treatment[order])
    control_count = np.cumsum(1 - treatment[order])
    # Wait until both arms have a few observations; early ratios explode otherwise.
    valid = (control_count >= 3) & (treated_count >= 3)
    if not valid.any():
        return 0.0, 0.0
    qini = treated_success[valid] - control_success[valid] * (
        treated_count[valid] / control_count[valid]
    )
    final = float(qini[-1])
    if final <= 0:
        return 0.0, 0.0
    normalized = float(np.clip(np.mean(qini / final), 0.0, 1.0))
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
    treatment = np.asarray(treatment, dtype=int)
    retained = np.asarray(retained, dtype=int)
    qini_auc, qini_coefficient = _qini(uplift, treatment, retained)
    order = np.argsort(uplift)[::-1]
    boundaries = np.linspace(0, len(order), 11, dtype=int)
    deciles: list[dict[str, Any]] = []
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


def cross_fit_evaluation(
    features: pd.DataFrame,
    retained: np.ndarray,
    treatment: np.ndarray,
    seed: int = 7,
    folds: int = 5,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Out-of-fold uplift for every experiment row, then a Qini/decile evaluation."""
    if folds < 2:
        raise ValueError("folds must be at least 2")
    missing = [column for column in FEATURES if column not in features.columns]
    if missing:
        raise ValueError(f"missing feature columns: {', '.join(missing)}")
    features = features.loc[:, list(FEATURES)]
    retained = np.asarray(retained, dtype=int)
    treatment = np.asarray(treatment, dtype=int)
    if np.unique(treatment).size < 2:
        raise ValueError("experiment needs both treated and control rows")
    rng = np.random.default_rng(seed + 11)
    order = rng.permutation(len(features))
    fold_indices = np.array_split(order, folds)
    raw = np.zeros(len(features), dtype=float)
    for index in range(folds):
        test_index = fold_indices[index]
        train_index = np.concatenate(
            [fold for position, fold in enumerate(fold_indices) if position != index]
        )
        if np.unique(treatment[train_index]).size < 2:
            raise ValueError("a cross-fitting fold lost one of the arms")
        model = _pipeline()
        model.fit(
            _design(features.iloc[train_index], treatment[train_index]),
            retained[train_index],
        )
        raw[test_index] = uplift_effect(model, features.iloc[test_index])

    observed = _observed_difference(
        np.ones(len(features), dtype=bool), treatment, retained
    )
    predicted_mean = float(raw.mean())
    if observed is not None and predicted_mean > 0:
        scale = float(np.clip(observed / predicted_mean, 0.1, 3.0))
    else:
        scale = 1.0
    return raw * scale, scale, evaluate_uplift(raw * scale, treatment, retained)


def train_uplift(
    features: pd.DataFrame,
    retained: np.ndarray,
    treatment: np.ndarray,
    seed: int = 7,
) -> tuple[UpliftBundle, dict[str, Any]]:
    features = features.loc[:, list(FEATURES)]
    retained = np.asarray(retained, dtype=int)
    treatment = np.asarray(treatment, dtype=int)
    _, scale, evaluation = cross_fit_evaluation(features, retained, treatment, seed=seed)

    model = _pipeline()
    model.fit(_design(features, treatment), retained)
    metadata: dict[str, Any] = {
        "features": list(FEATURES),
        "params": dict(UPLIFT_PARAMS),
        "model": "cross-fitted S-learner logistic with treatment interactions",
        "seed": seed,
        "rows": len(features),
        "uplift_scale": scale,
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
    raw = uplift_effect(bundle.model, subset)
    scale = float(bundle.metadata.get("uplift_scale", 1.0))
    return np.asarray(raw * scale, dtype=float)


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
    if not bundle.features or float(bundle.metadata.get("uplift_scale", 0)) <= 0:
        raise ValueError("uplift bundle has an invalid feature list or calibration scale")
    if "evaluation" not in bundle.metadata:
        raise ValueError("uplift bundle has no cross-fitted evaluation")
    return bundle
