from __future__ import annotations

import pytest

from churnpulse.model import ChurnBundle
from churnpulse.roi import OfferTerms, simulate_offer


def test_offer_economics_are_internally_consistent(dataset, churn_bundle, uplift_bundle) -> None:  # type: ignore[no-untyped-def]
    result = simulate_offer(
        churn_bundle, uplift_bundle, dataset.members, OfferTerms(cost_per_member=20, horizon_months=6)
    )
    assert 0 < result["targeted"] <= result["members"]
    assert 0 <= result["mean_churn_probability"] <= 1
    assert result["mean_predicted_uplift"] >= 0
    assert result["expected_saved_revenue"] > 0
    assert result["cost"] == pytest.approx(result["targeted"] * 20)
    assert result["net"] == pytest.approx(
        result["expected_saved_revenue"] - result["cost"], abs=0.01
    )
    assert result["roi"] == pytest.approx(result["net"] / result["cost"], abs=1e-6)
    assert result["break_even_uplift"] > 0


def test_budget_changes_targeting_and_policies(dataset, churn_bundle, uplift_bundle) -> None:  # type: ignore[no-untyped-def]
    result = simulate_offer(
        churn_bundle,
        uplift_bundle,
        dataset.members,
        OfferTerms(max_members=120),
    )
    assert result["targeted"] == 120
    assert result["at_risk"] >= 120
    assert len(result["policies"]) == 3
    assert {policy["policy"] for policy in result["policies"]} == {
        "churn_rank",
        "uplift_rank",
        "combined_rank",
    }
    assert all(policy["targeted"] == 120 for policy in result["policies"])


def test_sensitivity_grid(dataset, churn_bundle, uplift_bundle) -> None:  # type: ignore[no-untyped-def]
    result = simulate_offer(churn_bundle, uplift_bundle, dataset.members)
    assert len(result["sensitivity"]) == 12
    assert {row["uplift_factor"] for row in result["sensitivity"]} == {0.5, 0.75, 1.0, 1.25}
    for row in result["sensitivity"]:
        assert -1 <= row["roi"] <= 10


def test_terms_validation(dataset, churn_bundle, uplift_bundle) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="cost"):
        simulate_offer(churn_bundle, uplift_bundle, dataset.members, OfferTerms(cost_per_member=0))
    with pytest.raises(ValueError, match="horizon"):
        simulate_offer(churn_bundle, uplift_bundle, dataset.members, OfferTerms(horizon_months=0))
    with pytest.raises(ValueError, match="multiplier"):
        simulate_offer(
            churn_bundle, uplift_bundle, dataset.members, OfferTerms(uplift_multiplier=0)
        )


def test_no_members_at_risk(dataset, churn_bundle, uplift_bundle) -> None:  # type: ignore[no-untyped-def]
    impossible = ChurnBundle(
        churn_bundle.model,
        churn_bundle.features,
        1.1,
        churn_bundle.metadata,
    )
    with pytest.raises(ValueError, match="no members"):
        simulate_offer(impossible, uplift_bundle, dataset.members)
