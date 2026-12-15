"""Expected-value offer ROI using churn risk and randomised-experiment uplift."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .features import build_features, latest_snapshots
from .model import ChurnBundle, predict_churn
from .uplift import UpliftBundle, predict_uplift


@dataclass(frozen=True)
class OfferTerms:
    cost_per_member: float = 20.0
    horizon_months: int = 6
    uplift_multiplier: float = 1.0
    max_members: int | None = None


def _economics(
    selected: np.ndarray,
    uplift_scores: np.ndarray,
    fees: np.ndarray,
    terms: OfferTerms,
) -> dict[str, float]:
    expected = np.clip(uplift_scores[selected], 0.0, 1.0) * terms.uplift_multiplier
    revenue = float(np.sum(expected * fees[selected] * terms.horizon_months))
    cost = float(len(selected) * terms.cost_per_member)
    net = revenue - cost
    return {
        "targeted": float(len(selected)),
        "expected_saved_members": round(float(expected.sum()), 3),
        "expected_saved_revenue": round(revenue, 2),
        "cost": round(cost, 2),
        "net": round(net, 2),
        "roi": round(net / cost, 6) if cost else 0.0,
    }


def simulate_offer(
    churn: ChurnBundle,
    uplift: UpliftBundle,
    members: pd.DataFrame,
    terms: OfferTerms = OfferTerms(),
) -> dict[str, Any]:
    if terms.cost_per_member <= 0:
        raise ValueError("offer cost must be positive")
    if terms.horizon_months < 1:
        raise ValueError("horizon must be at least one month")
    if terms.uplift_multiplier <= 0:
        raise ValueError("uplift multiplier must be positive")
    if terms.max_members is not None and terms.max_members < 1:
        raise ValueError("max_members must be at least one")

    latest = latest_snapshots(members)
    features, _ = build_features(latest)
    churn_scores = predict_churn(churn, features)
    uplift_scores = np.clip(predict_uplift(uplift, features), 0.0, 1.0)
    at_risk = churn_scores >= churn.threshold
    pool = np.flatnonzero(at_risk)
    if pool.size == 0:
        raise ValueError("no members are at risk at the stored churn threshold")

    fees = latest["monthly_fee"].to_numpy(dtype=float)
    churn_order = pool[np.argsort(churn_scores[pool], kind="stable")[::-1]]
    uplift_order = pool[np.argsort(uplift_scores[pool], kind="stable")[::-1]]
    combined_score = churn_scores[pool] * np.clip(uplift_scores[pool], 0.0, 1.0)
    combined_order = pool[np.argsort(combined_score, kind="stable")[::-1]]

    selected = pool if terms.max_members is None else combined_order[: terms.max_members]
    economics = _economics(selected, uplift_scores, fees, terms)
    cost = float(economics["cost"])
    saved_revenue = float(economics["expected_saved_revenue"])
    revenue_per_uplift = float(np.sum(fees[selected] * terms.horizon_months))
    break_even = cost / revenue_per_uplift if revenue_per_uplift > 0 else None

    sensitivity = []
    for uplift_factor in (0.5, 0.75, 1.0, 1.25):
        for cost_factor in (0.75, 1.0, 1.25):
            revenue = saved_revenue * uplift_factor
            scenario_cost = cost * cost_factor
            sensitivity.append(
                {
                    "uplift_factor": uplift_factor,
                    "cost_factor": cost_factor,
                    "net": round(revenue - scenario_cost, 2),
                    "roi": round((revenue - scenario_cost) / scenario_cost, 6),
                }
            )

    policies: list[dict[str, Any]] = []
    if terms.max_members is not None:
        budget = int(selected.size)
        for name, order in (
            ("churn_rank", churn_order),
            ("uplift_rank", uplift_order),
            ("combined_rank", combined_order),
        ):
            policy = _economics(order[:budget], uplift_scores, fees, terms)
            policies.append({"policy": name, **policy})

    return {
        "offer": {
            "cost_per_member": terms.cost_per_member,
            "horizon_months": terms.horizon_months,
            "uplift_multiplier": terms.uplift_multiplier,
            "max_members": terms.max_members,
        },
        "members": len(latest),
        "targeted": int(selected.size),
        "at_risk": int(pool.size),
        "mean_churn_probability": round(float(churn_scores[selected].mean()), 6),
        "mean_predicted_uplift": round(float(uplift_scores[selected].mean()), 6),
        "expected_saved_members": economics["expected_saved_members"],
        "expected_saved_revenue": economics["expected_saved_revenue"],
        "cost": economics["cost"],
        "net": economics["net"],
        "roi": economics["roi"],
        "break_even_uplift": round(break_even, 6) if break_even is not None else None,
        "policies": policies,
        "sensitivity": sensitivity,
    }
