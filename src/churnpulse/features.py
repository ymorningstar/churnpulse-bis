"""Feature construction shared by churn and uplift models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import CHANNELS, FEATURES, PLAN_CLASSES, PLANS, STUDIOS

REQUIRED_RAW: tuple[str, ...] = (
    "member_id",
    "month",
    "tenure_months",
    "plan",
    "monthly_fee",
    "auto_renew",
    "classes_30d",
    "classes_prev_30d",
    "app_logins_30d",
    "missed_bookings_30d",
    "support_tickets_90d",
    "payment_failures_12m",
    "referrals_12m",
    "acquisition_channel",
    "home_studio",
    "month_of_year",
)


def build_features(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = [column for column in REQUIRED_RAW if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("dataset has no rows")

    plan = frame["plan"].astype(str)
    channel = frame["acquisition_channel"].astype(str)
    studio = frame["home_studio"].astype(str)
    for name, values, allowed in (
        ("plan", plan, PLANS),
        ("acquisition_channel", channel, CHANNELS),
        ("home_studio", studio, STUDIOS),
    ):
        unknown = sorted(set(values) - set(allowed))
        if unknown:
            raise ValueError(f"{name} has unknown values: {', '.join(unknown[:5])}")

    numeric = frame[
        [
            "tenure_months",
            "monthly_fee",
            "auto_renew",
            "classes_30d",
            "classes_prev_30d",
            "app_logins_30d",
            "missed_bookings_30d",
            "support_tickets_90d",
            "payment_failures_12m",
            "referrals_12m",
            "month_of_year",
        ]
    ].astype(float)
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("numeric features must be finite")

    features = pd.DataFrame(
        {
            "tenure_months": numeric["tenure_months"],
            "monthly_fee": numeric["monthly_fee"],
            "plan_code": plan.map(PLANS).astype(float),
            "auto_renew": numeric["auto_renew"],
            "classes_30d": numeric["classes_30d"],
            "classes_prev_30d": numeric["classes_prev_30d"],
            "class_change": numeric["classes_prev_30d"] - numeric["classes_30d"],
            "engagement": numeric["classes_30d"]
            / plan.map(PLAN_CLASSES).astype(float),
            "app_logins_30d": numeric["app_logins_30d"],
            "missed_bookings_30d": numeric["missed_bookings_30d"],
            "support_tickets_90d": numeric["support_tickets_90d"],
            "payment_failures_12m": numeric["payment_failures_12m"],
            "referrals_12m": numeric["referrals_12m"],
            "channel_code": channel.map(CHANNELS).astype(float),
            "studio_code": studio.map(STUDIOS).astype(float),
            "month_of_year": numeric["month_of_year"],
        },
        index=frame.index,
    ).loc[:, list(FEATURES)]
    meta = frame.loc[:, ["member_id", "month"]].copy()
    for column in ("signup_month", "churn_next", "treatment", "retained_90d", "true_uplift"):
        if column in frame.columns:
            meta[column] = frame[column]
    return features, meta


def latest_snapshots(members: pd.DataFrame) -> pd.DataFrame:
    ordered = members.sort_values(["member_id", "month"], kind="mergesort")
    return ordered.groupby("member_id", as_index=False).tail(1).reset_index(drop=True)
