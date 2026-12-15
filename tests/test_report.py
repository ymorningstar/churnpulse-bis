from __future__ import annotations

from pathlib import Path

from churnpulse.metrics import evaluate_churn
from churnpulse.model import predict_churn
from churnpulse.report import render_report, write_report
from churnpulse.retention import cohort_retention
from churnpulse.roi import simulate_offer


def _report(dataset, churn_bundle, uplift_bundle) -> str:  # type: ignore[no-untyped-def]
    labels = dataset.meta["churn_next"].to_numpy(dtype=int)
    test_index = dataset.split.test
    scores = predict_churn(churn_bundle, dataset.features[test_index])
    churn = evaluate_churn(labels[test_index], scores, churn_bundle.threshold)
    retention = cohort_retention(dataset.members, max_offsets=13)
    roi = simulate_offer(churn_bundle, uplift_bundle, dataset.members)
    return render_report(
        churn=churn,
        importance=[
            {"feature": "engagement", "importance": 0.12},
            {"feature": "payment_failures_12m", "importance": 0.04},
        ],
        retention=retention,
        uplift=uplift_bundle.metadata["evaluation"],
        roi=roi,
        split=dataset.split.describe(),
        source="<script>alert(1)</script>",
        uplift_scale=uplift_bundle.metadata["uplift_scale"],
    )


def test_report_contains_sections_and_escapes_source(dataset, churn_bundle, uplift_bundle) -> None:  # type: ignore[no-untyped-def]
    content = _report(dataset, churn_bundle, uplift_bundle)
    assert "<!doctype html>" in content
    assert "Churn model on the future window" in content
    assert "Cohort retention" in content
    assert "Randomised offer experiment" in content
    assert "Sensitivity" in content
    assert "<script>alert(1)</script>" not in content
    assert "&lt;script&gt;" in content
    assert "engagement" in content


def test_report_writes_nested_path(dataset, churn_bundle, uplift_bundle, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    content = _report(dataset, churn_bundle, uplift_bundle)
    target = write_report(tmp_path / "nested" / "retention.html", content)
    assert target.exists()
    assert target.read_text(encoding="utf-8") == content
