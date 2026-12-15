"""Cohort retention matrix computed from active member snapshots."""

from __future__ import annotations

from typing import Any

import pandas as pd


def cohort_retention(members: pd.DataFrame, max_offsets: int = 12) -> dict[str, Any]:
    if max_offsets < 1:
        raise ValueError("max_offsets must be at least 1")
    missing = [
        column for column in ("member_id", "month", "signup_month") if column not in members.columns
    ]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")
    months = sorted(members["month"].astype(str).unique())
    month_index = {month: index for index, month in enumerate(months)}
    sizes = members.groupby("signup_month")["member_id"].nunique()
    active = members.groupby(["signup_month", "month"]).size()
    cohorts: list[dict[str, Any]] = []
    for cohort in sorted(sizes.index):
        cohort_month = str(cohort)
        if cohort_month not in month_index:
            raise ValueError(f"signup month {cohort_month} is outside the observation window")
        start = month_index[cohort_month]
        size = int(sizes.loc[cohort])
        cells: list[float | None] = []
        for offset in range(max_offsets):
            target = start + offset
            if target > len(months) - 1:
                cells.append(None)
                continue
            count = int(active.get((cohort, months[target]), 0))
            cells.append(round(count / size, 6))
        cohorts.append({"cohort": cohort_month, "size": size, "retention": cells})

    def average(offset: int) -> float | None:
        values = [
            row["retention"][offset]
            for row in cohorts
            if offset < len(row["retention"]) and row["retention"][offset] is not None
        ]
        return round(sum(values) / len(values), 6) if values else None

    return {
        "months": months,
        "max_offsets": max_offsets,
        "cohorts": cohorts,
        "summary": {
            "month_1": average(1),
            "month_3": average(3),
            "month_6": average(6),
            "month_12": average(12),
        },
    }
