"""Churn model training, persistence, and scoring with a temporal split."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .metrics import evaluate_churn, select_threshold
from .schema import FEATURES

CHURN_PARAMS: dict[str, Any] = {
    "max_iter": 300,
    "learning_rate": 0.06,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 25,
    "l2_regularization": 1.0,
}


@dataclass
class ChurnBundle:
    model: HistGradientBoostingClassifier
    features: tuple[str, ...]
    threshold: float
    metadata: dict[str, Any]


@dataclass
class MonthSplit:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    train_months: list[str]
    validation_months: list[str]
    test_months: list[str]
    counts: dict[str, dict[str, int]]

    def describe(self) -> dict[str, Any]:
        return {
            "train_months": [self.train_months[0], self.train_months[-1]],
            "validation_months": [self.validation_months[0], self.validation_months[-1]],
            "test_months": [self.test_months[0], self.test_months[-1]],
            "counts": self.counts,
        }


def split_by_month(
    meta: pd.DataFrame, train_fraction: float = 0.6, validation_fraction: float = 0.2
) -> MonthSplit:
    if not 0.1 <= train_fraction < 0.95:
        raise ValueError("train_fraction must be in [0.1, 0.95)")
    if not 0.05 <= validation_fraction < 0.5:
        raise ValueError("validation_fraction must be in [0.05, 0.5)")
    months = sorted(meta["month"].astype(str).unique())
    if len(months) < 5:
        raise ValueError("at least five distinct months are required")
    train_end = max(1, int(len(months) * train_fraction))
    validation_end = max(train_end + 1, int(len(months) * (train_fraction + validation_fraction)))
    train_months = months[:train_end]
    validation_months = months[train_end:validation_end]
    test_months = months[validation_end:]
    if not validation_months or not test_months:
        raise ValueError("temporal split leaves an empty validation or test window")
    month = meta["month"].astype(str)
    labels = meta["churn_next"].to_numpy(dtype=int) if "churn_next" in meta.columns else None
    masks = {
        "train": month.isin(train_months).to_numpy(),
        "validation": month.isin(validation_months).to_numpy(),
        "test": month.isin(test_months).to_numpy(),
    }
    counts: dict[str, dict[str, int]] = {}
    for name, mask in masks.items():
        counts[name] = {"rows": int(mask.sum())}
        if labels is not None:
            counts[name]["churn"] = int(labels[mask].sum())
    return MonthSplit(
        masks["train"],
        masks["validation"],
        masks["test"],
        train_months,
        validation_months,
        test_months,
        counts,
    )


def train_churn(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_validation: pd.DataFrame,
    y_validation: np.ndarray,
    split: MonthSplit,
    seed: int = 7,
) -> ChurnBundle:
    missing = [column for column in FEATURES if column not in X_train.columns]
    if missing:
        raise ValueError(f"missing feature columns: {', '.join(missing)}")
    X_train = X_train.loc[:, list(FEATURES)]
    X_validation = X_validation.loc[:, list(FEATURES)]
    y_train = np.asarray(y_train, dtype=int)
    positives = int(y_train.sum())
    if positives == 0:
        raise ValueError("training window contains no churn events")
    weight = (len(y_train) - positives) / positives
    sample_weight = np.where(y_train == 1, weight, 1.0)
    model = HistGradientBoostingClassifier(**CHURN_PARAMS, random_state=seed)
    model.fit(X_train, y_train, sample_weight=sample_weight)
    validation_scores = model.predict_proba(X_validation)[:, 1]
    threshold, validation_f1 = select_threshold(
        np.asarray(y_validation, dtype=int),
        validation_scores,
    )
    validation = evaluate_churn(
        np.asarray(y_validation, dtype=int), validation_scores, threshold
    ).as_dict()
    metadata: dict[str, Any] = {
        "features": list(FEATURES),
        "threshold": threshold,
        "validation_f1": validation_f1,
        "validation": validation,
        "split": split.describe(),
        "params": dict(CHURN_PARAMS),
        "seed": seed,
        "train_rows": len(X_train),
        "train_churn": positives,
        "created_at": datetime.now(UTC).isoformat(),
    }
    return ChurnBundle(model, FEATURES, threshold, metadata)


def predict_churn(bundle: ChurnBundle, features: pd.DataFrame) -> np.ndarray:
    missing = [column for column in bundle.features if column not in features.columns]
    if missing:
        raise ValueError(f"missing feature columns: {', '.join(missing)}")
    subset = features.loc[:, list(bundle.features)]
    if not np.isfinite(subset.to_numpy()).all():
        raise ValueError("features contain non-finite values")
    scores = np.asarray(bundle.model.predict_proba(subset)[:, 1], dtype=float)
    return np.clip(scores, 0.0, 1.0)


def metadata_path(path: Path | str) -> Path:
    target = Path(path)
    return target.with_name(f"{target.name}.meta.json")


def save_churn(bundle: ChurnBundle, path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target)
    metadata_path(target).write_text(json.dumps(bundle.metadata, indent=2) + "\n", encoding="utf-8")
    return target


def load_churn(path: Path | str) -> ChurnBundle:
    target = Path(path)
    if not target.exists():
        raise ValueError(f"model not found: {target}")
    bundle = joblib.load(target)
    if not isinstance(bundle, ChurnBundle):
        raise ValueError("model file does not contain a churn bundle")
    if not bundle.features or not 0 < bundle.threshold < 1:
        raise ValueError("model bundle has invalid features or threshold")
    if "features" in bundle.metadata and list(bundle.features) != bundle.metadata["features"]:
        raise ValueError("model metadata does not match the stored feature order")
    return bundle
