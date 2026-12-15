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

    latest = latest_snapshots(members)
    features, _ = build_features(latest)
    churn_scores = predict_churn(churn, features)
    uplift_scores = np.clip(predict_uplift(uplift, features), 0.0, 1.0)
    targeted = churn_scores >= churn.threshold
    count = int(targeted.sum())
    if count == 0:
        raise ValueError("no members are at risk at the stored churn threshold")

    fees = latest.loc[targeted, "monthly_fee"].to_numpy(dtype=float)
    expected_uplift = np.clip(uplift_scores[targeted], 0.0, 1.0) * terms.uplift_multiplier
    revenue_series = expected_uplift * fees * terms.horizon_months
    saved_revenue = float(revenue_series.sum())
    cost = float(count * terms.cost_per_member)
    net = saved_revenue - cost
    roi = net / cost if cost else 0.0
    revenue_per_uplift = float(np.sum(fees * terms.horizon_months))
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

    return {
        "offer": {
            "cost_per_member": terms.cost_per_member,
            "horizon_months": terms.horizon_months,
            "uplift_multiplier": terms.uplift_multiplier,
        },
        "members": int(len(latest)),
        "targeted": count,
        "mean_churn_probability": round(float(churn_scores[targeted].mean()), 6),
        "mean_predicted_uplift": round(float(uplift_scores[targeted].mean()), 6),
        "expected_saved_members": round(float(expected_uplift.sum()), 3),
        "expected_saved_revenue": round(saved_revenue, 2),
        "cost": round(cost, 2),
        "net": round(net, 2),
        "roi": round(roi, 6),
        "break_even_uplift": round(break_even, 6) if break_even is not None else None,
        "sensitivity": sensitivity,
    }
