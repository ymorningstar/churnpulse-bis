"""Dataset contracts and categorical encodings."""

from __future__ import annotations

import pandas as pd

MEMBERS_COLUMNS: tuple[str, ...] = (
    "member_id",
    "month",
    "signup_month",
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
    "churn_next",
)

EXPERIMENT_COLUMNS: tuple[str, ...] = (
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
    "treatment",
    "retained_90d",
    "true_uplift",
)

FEATURES: tuple[str, ...] = (
    "tenure_months",
    "monthly_fee",
    "plan_code",
    "auto_renew",
    "classes_30d",
    "classes_prev_30d",
    "class_change",
    "engagement",
    "app_logins_30d",
    "missed_bookings_30d",
    "support_tickets_90d",
    "payment_failures_12m",
    "referrals_12m",
    "channel_code",
    "studio_code",
    "month_of_year",
)

PLANS: dict[str, int] = {"flex": 0, "standard": 1, "unlimited": 2}
PLAN_FEES: dict[str, float] = {"flex": 59.0, "standard": 89.0, "unlimited": 139.0}
PLAN_CLASSES: dict[str, float] = {"flex": 4.0, "standard": 8.0, "unlimited": 14.0}
CHANNELS: dict[str, int] = {
    "referral": 0,
    "walk_in": 1,
    "instagram": 2,
    "google": 3,
    "corporate": 4,
}
STUDIOS: dict[str, int] = {"cairo": 0, "alexandria": 1, "dubai": 2, "riyadh": 3}


def validate_members(frame: pd.DataFrame) -> None:
    missing = [column for column in MEMBERS_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("members dataset has no rows")
    if frame.duplicated(["member_id", "month"]).any():
        raise ValueError("member_id + month must be unique")
    if not frame["churn_next"].isin([0, 1]).all():
        raise ValueError("churn_next must be 0 or 1")
    categorical = (("plan", PLANS), ("acquisition_channel", CHANNELS), ("home_studio", STUDIOS))
    for column, allowed in categorical:
        unknown = sorted(set(frame[column].astype(str)) - set(allowed))
        if unknown:
            raise ValueError(f"{column} has unknown values: {', '.join(unknown[:5])}")
    numeric = (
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
    )
    for column in numeric:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any():
            raise ValueError(f"{column} must be numeric")


def validate_experiment(frame: pd.DataFrame) -> None:
    missing = [column for column in EXPERIMENT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("experiment has no rows")
    if not frame["treatment"].isin([0, 1]).all():
        raise ValueError("treatment must be 0 or 1")
    if not frame["retained_90d"].isin([0, 1]).all():
        raise ValueError("retained_90d must be 0 or 1")
    if frame["treatment"].nunique() < 2:
        raise ValueError("experiment needs both treated and control rows")
    categorical = (("plan", PLANS), ("acquisition_channel", CHANNELS), ("home_studio", STUDIOS))
    for column, allowed in categorical:
        unknown = sorted(set(frame[column].astype(str)) - set(allowed))
        if unknown:
            raise ValueError(f"{column} has unknown values: {', '.join(unknown[:5])}")
