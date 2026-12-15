from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from churnpulse.features import build_features
from churnpulse.metrics import evaluate_churn
from churnpulse.model import (
    load_churn,
    metadata_path,
    predict_churn,
    save_churn,
    split_by_month,
    train_churn,
)
from churnpulse.schema import FEATURES


def test_month_split_is_temporal(dataset) -> None:  # type: ignore[no-untyped-def]
    split = dataset.split
    assert not np.any(split.train & split.validation)
    assert not np.any(split.train & split.test)
    assert not np.any(split.validation & split.test)
    assert split.train.sum() + split.validation.sum() + split.test.sum() == len(dataset.meta)
    assert max(split.train_months) < min(split.validation_months)
    assert max(split.validation_months) < min(split.test_months)
    assert set(split.counts) == {"train", "validation", "test"}


def test_split_validation(dataset) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        split_by_month(dataset.meta, train_fraction=0.99)
    with pytest.raises(ValueError):
        split_by_month(dataset.meta, train_fraction=0.5, validation_fraction=0.6)


def test_churn_bundle_metadata(dataset, churn_bundle) -> None:  # type: ignore[no-untyped-def]
    assert churn_bundle.features == FEATURES
    assert 0 < churn_bundle.threshold < 1
    assert churn_bundle.metadata["features"] == list(FEATURES)
    labels = dataset.meta["churn_next"].to_numpy(dtype=int)
    scores = predict_churn(churn_bundle, dataset.features[dataset.split.test])
    assert scores.shape == (int(dataset.split.test.sum()),)
    assert ((scores >= 0) & (scores <= 1)).all()
    evaluation = evaluate_churn(
        labels[dataset.split.test], scores, churn_bundle.threshold
    )
    assert evaluation.average_precision > 0.05
    assert evaluation.roc_auc > 0.5


def test_churn_round_trip(dataset, churn_bundle, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    path = save_churn(churn_bundle, tmp_path / "churn.joblib")
    assert path.exists()
    assert metadata_path(path).exists()
    restored = load_churn(path)
    assert restored.threshold == churn_bundle.threshold
    assert restored.features == churn_bundle.features
    original = predict_churn(churn_bundle, dataset.features[dataset.split.test])
    replayed = predict_churn(restored, dataset.features[dataset.split.test])
    assert np.allclose(original, replayed, atol=1e-12)


def test_scoring_guards(dataset, churn_bundle) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="missing feature columns"):
        predict_churn(churn_bundle, dataset.features[dataset.split.test].drop(columns=["engagement"]))
    broken = dataset.features[dataset.split.test].copy()
    broken.iloc[0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        predict_churn(churn_bundle, broken)


def test_training_without_churn_is_rejected(dataset) -> None:  # type: ignore[no-untyped-def]
    labels = np.zeros(len(dataset.meta), dtype=int)
    with pytest.raises(ValueError, match="no churn"):
        train_churn(
            dataset.features[dataset.split.train],
            labels[dataset.split.train],
            dataset.features[dataset.split.validation],
            labels[dataset.split.validation],
            dataset.split,
        )


def test_missing_model_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="model not found"):
        load_churn(tmp_path / "absent.joblib")


def test_feature_builder_accepts_experiment(dataset) -> None:  # type: ignore[no-untyped-def]
    features, meta = build_features(dataset.experiment)
    assert tuple(features.columns) == FEATURES
    assert "treatment" in meta.columns
    assert "retained_90d" in meta.columns
