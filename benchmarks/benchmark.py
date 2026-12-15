"""Measured churnpulse pipeline: simulation, features, churn, retention, uplift, ROI, report."""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance

from churnpulse import __version__
from churnpulse.features import build_features
from churnpulse.metrics import evaluate_churn
from churnpulse.model import predict_churn, save_churn, split_by_month, train_churn
from churnpulse.report import render_report, write_report
from churnpulse.retention import cohort_retention
from churnpulse.roi import OfferTerms, simulate_offer
from churnpulse.simulator import SimulationConfig, simulate_members, simulate_offer_experiment
from churnpulse.uplift import predict_uplift, save_uplift, train_uplift


def timed(label: str, function):
    started = time.perf_counter()
    value = function()
    elapsed = time.perf_counter() - started
    print(f"{label:<40} {elapsed:8.3f} s")
    return value, elapsed


def main() -> int:
    results: dict[str, object] = {}
    config = SimulationConfig()
    members, results["simulate_members_s"] = timed("simulate memberships", lambda: simulate_members(config))
    experiment, results["simulate_experiment_s"] = timed(
        "simulate offer experiment", lambda: simulate_offer_experiment(members, config)
    )
    results["rows"] = int(len(members))
    results["members"] = int(members["member_id"].nunique())
    results["row_churn_rate"] = round(float(members["churn_next"].mean()), 6)
    results["experiment_rows"] = int(len(experiment))
    results["true_uplift"] = round(float(experiment["true_uplift"].mean()), 6)

    (features, meta), results["features_s"] = timed(
        "build features", lambda: build_features(members)
    )
    split, results["split_s"] = timed("split by month", lambda: split_by_month(meta))
    results["split_counts"] = split.counts
    labels = meta["churn_next"].to_numpy(dtype=int)

    churn, results["churn_train_s"] = timed(
        "train churn model",
        lambda: train_churn(
            features[split.train],
            labels[split.train],
            features[split.validation],
            labels[split.validation],
            split,
            seed=config.seed,
        ),
    )
    scores = predict_churn(churn, features[split.test])
    evaluation = evaluate_churn(labels[split.test], scores, churn.threshold)
    results["churn"] = evaluation.as_dict()

    started = time.perf_counter()
    for _ in range(3):
        predict_churn(churn, features[split.test])
    elapsed = (time.perf_counter() - started) / 3
    results["churn_rows_per_s"] = round(len(scores) / elapsed, 1)

    retention, results["retention_s"] = timed(
        "cohort retention", lambda: cohort_retention(members, max_offsets=13)
    )
    results["retention_summary"] = retention["summary"]

    experiment_features, _ = build_features(experiment)
    (uplift, uplift_evaluation), results["uplift_train_s"] = timed(
        "train cross-fitted uplift",
        lambda: train_uplift(
            experiment_features,
            experiment["retained_90d"].to_numpy(dtype=int),
            experiment["treatment"].to_numpy(dtype=int),
            seed=config.seed,
        ),
    )
    results["uplift"] = uplift_evaluation
    results["uplift_scale"] = uplift.metadata["uplift_scale"]

    started = time.perf_counter()
    predict_uplift(uplift, experiment_features)
    results["uplift_predict_ms"] = round(1000 * (time.perf_counter() - started), 2)

    roi, results["roi_s"] = timed(
        "offer ROI (budget 1000)",
        lambda: simulate_offer(
            churn,
            uplift,
            members,
            OfferTerms(cost_per_member=20, horizon_months=6, max_members=1000),
        ),
    )
    results["roi"] = {
        key: roi[key]
        for key in (
            "targeted",
            "at_risk",
            "mean_churn_probability",
            "mean_predicted_uplift",
            "expected_saved_revenue",
            "cost",
            "net",
            "roi",
            "break_even_uplift",
            "policies",
        )
    }

    sample = features[split.test].iloc[:1500]
    target = labels[split.test][:1500]
    importance = permutation_importance(
        churn.model,
        sample,
        target,
        scoring="average_precision",
        n_repeats=3,
        random_state=7,
    )
    importance_rows = [
        {"feature": name, "importance": round(max(float(value), 0.0), 6)}
        for name, value in zip(churn.features, importance.importances_mean, strict=True)
    ]
    importance_rows.sort(key=lambda row: float(row["importance"]), reverse=True)

    started = time.perf_counter()
    content = render_report(
        evaluation,
        importance_rows,
        retention,
        uplift.metadata["evaluation"],
        roi,
        split.describe(),
        source="benchmark",
        uplift_scale=float(uplift.metadata["uplift_scale"]),
    )
    write_report("benchmarks/tmp/retention.html", content)
    results["report_s"] = round(time.perf_counter() - started, 4)

    churn_path = Path("benchmarks/tmp/churn.joblib")
    uplift_path = Path("benchmarks/tmp/uplift.joblib")
    save_churn(churn, churn_path)
    save_uplift(uplift, uplift_path)
    results["churn_model_bytes"] = churn_path.stat().st_size
    results["uplift_model_bytes"] = uplift_path.stat().st_size

    results["environment"] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "churnpulse": __version__,
    }
    print(json.dumps(results, indent=2))
    target_path = Path("benchmarks/tmp/results.json")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    target_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
