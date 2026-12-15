from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from churnpulse.uplift import (
    cross_fit_evaluation,
    evaluate_uplift,
    load_uplift,
    predict_uplift,
    save_uplift,
    train_uplift,
    uplift_metadata_path,
)


def test_cross_fit_outputs_cover_every_row(dataset) -> None:  # type: ignore[no-untyped-def]
    predictions, scale, evaluation = cross_fit_evaluation(
        dataset.experiment_features,
        dataset.experiment["retained_90d"].to_numpy(dtype=int),
        dataset.experiment["treatment"].to_numpy(dtype=int),
        seed=5,
    )
    assert predictions.shape == (len(dataset.experiment),)
    assert 0.1 <= scale <= 3.0
    assert 0 <= evaluation["qini_auc"] <= 1
    assert len(evaluation["deciles"]) == 10
    assert evaluation["treated"] + evaluation["control"] == len(dataset.experiment)


def test_uplift_bundle_metadata_and_prediction(dataset, uplift_bundle) -> None:  # type: ignore[no-untyped-def]
    assert uplift_bundle.metadata["rows"] == len(dataset.experiment)
    assert uplift_bundle.metadata["uplift_scale"] > 0
    predictions = predict_uplift(uplift_bundle, dataset.experiment_features)
    assert predictions.shape == (len(dataset.experiment),)
    assert np.isfinite(predictions).all()
    assert np.all(predictions > -1) and np.all(predictions < 1)


def test_uplift_round_trip(dataset, uplift_bundle, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    path = save_uplift(uplift_bundle, tmp_path / "uplift.joblib")
    assert path.exists()
    assert uplift_metadata_path(path).exists()
    restored = load_uplift(path)
    assert restored.metadata["uplift_scale"] == uplift_bundle.metadata["uplift_scale"]
    first = predict_uplift(uplift_bundle, dataset.experiment_features)
    second = predict_uplift(restored, dataset.experiment_features)
    assert np.allclose(first, second, atol=1e-12)


def test_manual_evaluation_is_well_formed() -> None:
    rng = np.random.default_rng(4)
    treatment = (rng.random(600) < 0.5).astype(int)
    signal = rng.normal(size=600)
    retained = (
        rng.random(600) < 0.35 + 0.12 * treatment + 0.18 * treatment * signal
    ).astype(int)
    evaluation = evaluate_uplift(signal, treatment, retained)
    assert 0 <= evaluation["qini_auc"] <= 1
    assert 0 < evaluation["treated"] < 600
    assert len(evaluation["deciles"]) == 10
    assert all(cell["rows"] > 0 for cell in evaluation["deciles"])
    assert evaluation["top_30pct_uplift"] is None or isinstance(
        evaluation["top_30pct_uplift"], float
    )


def test_training_guards(dataset) -> None:  # type: ignore[no-untyped-def]
    retained = dataset.experiment["retained_90d"].to_numpy(dtype=int)
    treatment = dataset.experiment["treatment"].to_numpy(dtype=int)
    with pytest.raises(ValueError, match="missing feature columns"):
        cross_fit_evaluation(
            dataset.experiment_features.drop(columns=["engagement"]),
            retained,
            treatment,
            seed=5,
        )
    with pytest.raises(ValueError, match="both"):
        train_uplift(dataset.experiment_features, retained, np.ones(len(treatment), dtype=int))
    with pytest.raises(ValueError, match="folds"):
        cross_fit_evaluation(dataset.experiment_features, retained, treatment, folds=1)


def test_missing_uplift_model(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="uplift model not found"):
        load_uplift(tmp_path / "absent.joblib")
