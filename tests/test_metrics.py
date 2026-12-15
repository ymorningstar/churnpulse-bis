from __future__ import annotations

import math

import numpy as np
import pytest

from churnpulse.metrics import evaluate_churn, select_threshold, top_decile


def test_threshold_and_perfect_separation() -> None:
    labels = np.array([0] * 90 + [1] * 10)
    scores = np.concatenate([np.linspace(0.0, 0.2, 90), np.linspace(0.8, 1.0, 10)])
    threshold, f1 = select_threshold(labels, scores)
    assert 0.2 <= threshold <= 0.8
    assert f1 == pytest.approx(1.0)
    evaluation = evaluate_churn(labels, scores, threshold)
    assert evaluation.average_precision == pytest.approx(1.0)
    assert evaluation.roc_auc == pytest.approx(1.0)
    assert evaluation.precision == pytest.approx(1.0)
    assert evaluation.recall == pytest.approx(1.0)
    assert evaluation.confusion == {
        "true_negative": 90,
        "false_positive": 0,
        "false_negative": 0,
        "true_positive": 10,
    }


def test_calibration_and_top_decile_cover_rows() -> None:
    labels = np.array([0, 0, 1, 1, 0, 1, 0, 0, 1, 1])
    scores = np.linspace(0.0, 1.0, 10)
    evaluation = evaluate_churn(labels, scores, 0.5)
    assert sum(int(bucket["count"]) for bucket in evaluation.calibration) == len(labels)
    assert evaluation.top_decile["rows"] == 1
    assert evaluation.top_decile["precision"] == pytest.approx(1.0)


def test_no_positives_is_handled() -> None:
    labels = np.zeros(20, dtype=int)
    scores = np.linspace(0.1, 0.9, 20)
    threshold, f1 = select_threshold(labels, scores)
    assert threshold == 0.5
    assert f1 == 0.0
    evaluation = evaluate_churn(labels, scores, 0.1)
    assert math.isnan(evaluation.roc_auc)
    assert evaluation.alerts == 20


def test_top_decile_helper() -> None:
    labels = np.array([0] * 90 + [1] * 10)
    scores = np.concatenate([np.linspace(0.0, 0.2, 90), np.linspace(0.8, 1.0, 10)])
    result = top_decile(labels, scores)
    assert result["rows"] == 10
    assert result["precision"] == pytest.approx(1.0)
    assert result["recall"] == pytest.approx(1.0)
