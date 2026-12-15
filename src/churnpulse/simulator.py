"""Deterministic synthetic membership and offer-experiment generator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import (
    CHANNELS,
    EXPERIMENT_COLUMNS,
    MEMBERS_COLUMNS,
    PLAN_CLASSES,
    PLAN_FEES,
    STUDIOS,
)

PLAN_NAMES = ("flex", "standard", "unlimited")


@dataclass(frozen=True)
class SimulationConfig:
    members: int = 12000
    months: int = 24
    seed: int = 7
    start_year: int = 2024
    start_month: int = 1
    experiment_size: int = 5000


def month_labels(start_year: int, start_month: int, months: int) -> list[str]:
    labels = []
    year, month = start_year, start_month
    for _ in range(months):
        labels.append(f"{year:04d}-{month:02d}")
        month += 1
        if month > 12:
            month = 1
            year += 1
    return labels


def simulate_members(config: SimulationConfig = SimulationConfig()) -> pd.DataFrame:
    if config.members < 100:
        raise ValueError("members must be at least 100")
    if config.months < 6:
        raise ValueError("months must be at least 6")

    rng = np.random.default_rng(config.seed)
    labels = month_labels(config.start_year, config.start_month, config.months)
    count = config.members
    ids = np.array([f"M{index:05d}" for index in range(count)])
    signup_index = rng.integers(0, config.months, count)
    plan_index = rng.choice(3, size=count, p=[0.35, 0.45, 0.20])
    base_fee = np.array([PLAN_FEES[PLAN_NAMES[index]] for index in plan_index])
    promo = rng.random(count) < 0.15
    fees = np.where(promo, np.round(base_fee * 0.85, 2), base_fee)
    auto_renew = rng.random(count) < 0.75
    channel_index = rng.choice(len(CHANNELS), size=count, p=[0.22, 0.18, 0.28, 0.22, 0.10])
    studio_index = rng.choice(len(STUDIOS), size=count, p=[0.35, 0.20, 0.25, 0.20])
    engagement_base = np.clip(rng.lognormal(0.0, 0.32, count), 0.35, 2.2)
    price_sensitivity = rng.beta(2.2, 2.0, count)
    member_effect = rng.normal(0.0, 0.30, count)

    rows: list[dict[str, object]] = []
    for index in range(count):
        plan = PLAN_NAMES[int(plan_index[index])]
        base_classes = PLAN_CLASSES[plan]
        engagement = float(engagement_base[index])
        tenure = 0
        month_index = int(signup_index[index])
        previous_classes = base_classes * engagement
        ticket_window: deque[int] = deque(maxlen=3)
        failure_window: deque[int] = deque(maxlen=12)
        referral_window: deque[int] = deque(maxlen=12)

        while month_index < config.months:
            engagement = float(
                np.clip(
                    engagement
                    + 0.08 * (float(engagement_base[index]) - engagement)
                    + rng.normal(0.0, 0.12),
                    0.25,
                    2.5,
                )
            )
            if rng.random() < 0.06:
                engagement = max(0.2, engagement - rng.uniform(0.2, 0.5))

            classes = float(
                np.clip(round(base_classes * engagement + rng.normal(0.0, 1.5)), 0, 40)
            )
            logins = float(np.clip(round(classes * 1.4 + rng.normal(0.0, 2.0)), 0, 90))
            missed = float(rng.poisson(max(0.15, 2.6 - engagement * 1.2)))
            tickets = int(rng.poisson(max(0.03, 0.45 - engagement * 0.22)))
            ticket_window.append(tickets)
            failure = int(
                (not bool(auto_renew[index]) and rng.random() < 0.05)
                or rng.random() < 0.02
            )
            failure_window.append(failure)
            referral = int(rng.poisson(0.04 + engagement * 0.035))
            referral_window.append(referral)

            month_label = labels[month_index]
            month_of_year = (config.start_month - 1 + month_index) % 12 + 1
            season = 0.25 if month_of_year in (1, 2) else (
                -0.15 if month_of_year in (7, 8) else (0.20 if month_of_year in (9, 10) else 0.0)
            )
            plan_coefficient = {"flex": 0.55, "standard": 0.20, "unlimited": -0.15}[plan]
            low_attendance = classes < base_classes * 0.35
            attendance_drop = previous_classes - classes > 2
            hazard = (
                -3.30
                + plan_coefficient
                + 1.90 * low_attendance
                + 0.70 * attendance_drop
                + 1.25 * (logins < 2)
                + 0.55 * sum(failure_window)
                + 0.30 * sum(ticket_window)
                + 0.65 * (missed > 2)
                + 0.90 * (not bool(auto_renew[index]))
                + 0.70 * float(price_sensitivity[index]) * float(fees[index]) / 89.0
                - 0.070 * min(tenure, 18)
                + float(member_effect[index])
                + season
                + rng.normal(0.0, 0.20)
            )
            churn_probability = 1.0 / (1.0 + np.exp(-hazard))
            churn = rng.random() < churn_probability

            rows.append(
                {
                    "member_id": str(ids[index]),
                    "month": month_label,
                    "signup_month": labels[int(signup_index[index])],
                    "tenure_months": tenure,
                    "plan": plan,
                    "monthly_fee": float(fees[index]),
                    "auto_renew": int(auto_renew[index]),
                    "classes_30d": int(classes),
                    "classes_prev_30d": round(previous_classes),
                    "app_logins_30d": int(logins),
                    "missed_bookings_30d": int(missed),
                    "support_tickets_90d": int(sum(ticket_window)),
                    "payment_failures_12m": int(sum(failure_window)),
                    "referrals_12m": int(sum(referral_window)),
                    "acquisition_channel": list(CHANNELS)[int(channel_index[index])],
                    "home_studio": list(STUDIOS)[int(studio_index[index])],
                    "month_of_year": month_of_year,
                    "churn_next": int(churn),
                }
            )
            if churn:
                break
            previous_classes = classes
            tenure += 1
            month_index += 1

    frame = pd.DataFrame(rows, columns=list(MEMBERS_COLUMNS))
    return frame.sort_values(["month", "member_id"], kind="mergesort").reset_index(drop=True)


def _observed_engagement(row: pd.Series) -> float:
    base = PLAN_CLASSES[str(row["plan"])]
    return float(min(max(float(row["classes_30d"]) / base, 0.0), 1.5))


def simulate_offer_experiment(
    members: pd.DataFrame,
    config: SimulationConfig = SimulationConfig(),
) -> pd.DataFrame:
    """Sample at-risk snapshots and randomise a retention offer with heterogeneous uplift."""
    rng = np.random.default_rng(config.seed + 1)
    at_risk = members.loc[members["tenure_months"] >= 2].copy()
    risk_points = (
        (at_risk["classes_30d"] < at_risk["plan"].map(PLAN_CLASSES) * 0.5).astype(int)
        + (at_risk["app_logins_30d"] < 2).astype(int)
        + (at_risk["missed_bookings_30d"] > 2).astype(int)
        + (at_risk["payment_failures_12m"] > 0).astype(int)
        + (at_risk["auto_renew"] == 0).astype(int)
    )
    candidates = at_risk.loc[risk_points >= 1].copy()
    candidates = (
        candidates.sort_values("tenure_months")
        .groupby("member_id", as_index=False)
        .tail(1)
    )
    if len(candidates) > config.experiment_size:
        chosen = rng.choice(len(candidates), size=config.experiment_size, replace=False)
        candidates = candidates.iloc[np.sort(chosen)]
    if candidates.empty:
        raise ValueError("no at-risk members available for the experiment")

    treatment = (rng.random(len(candidates)) < 0.5).astype(int)
    engagement = np.array([_observed_engagement(row) for _, row in candidates.iterrows()])
    price_sensitivity = np.clip(1.0 - engagement / 1.5, 0.0, 1.0)
    base_logit = (
        -0.15
        + 1.20 * np.minimum(engagement, 1.2)
        + 0.50 * candidates["auto_renew"].to_numpy(dtype=float)
        - 0.90 * price_sensitivity
        + 0.15 * candidates["referrals_12m"].to_numpy(dtype=float)
        - 0.03 * candidates["tenure_months"].to_numpy(dtype=float)
    )
    effect = (
        0.05
        + 0.40 * price_sensitivity
        + 0.18 * (1.0 - np.minimum(engagement, 1.0))
        - 0.05 * np.minimum(candidates["tenure_months"].to_numpy(dtype=float), 12.0) / 12.0
    )
    probability_control = 1.0 / (1.0 + np.exp(-base_logit))
    probability_treated = 1.0 / (1.0 + np.exp(-(base_logit + effect)))
    true_uplift = probability_treated - probability_control
    retention_probability = np.where(treatment == 1, probability_treated, probability_control)
    retained = (rng.random(len(candidates)) < retention_probability).astype(int)

    frame = candidates.loc[
        :, [column for column in EXPERIMENT_COLUMNS if column in candidates.columns]
    ].copy()
    frame["treatment"] = treatment
    frame["retained_90d"] = retained
    frame["true_uplift"] = true_uplift
    return frame.loc[:, list(EXPERIMENT_COLUMNS)].reset_index(drop=True)


def write_members(frame: pd.DataFrame, path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
    return target


def write_experiment(frame: pd.DataFrame, path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False)
    return target


def load_members(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in MEMBERS_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    return frame


def load_experiment(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in EXPERIMENT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    return frame
