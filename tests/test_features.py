from __future__ import annotations

import numpy as np
import pytest

from churnpulse.features import build_features, latest_snapshots
from churnpulse.schema import FEATURES


def test_feature_contract_and_alignment(dataset) -> None:  # type: ignore[no-untyped-def]
    features, meta = build_features(dataset.members)
    assert tuple(features.columns) == FEATURES
    assert len(features) == len(meta) == len(dataset.members)
    assert features.index.equals(dataset.members.index)
    assert np.isfinite(features.to_numpy()).all()
    assert meta["churn_next"].isin([0, 1]).all()


def test_derived_features(dataset) -> None:  # type: ignore[no-untyped-def]
    features = dataset.features
    assert np.allclose(
        features["class_change"],
        dataset.members["classes_prev_30d"] - dataset.members["classes_30d"],
    )
    expected_engagement = dataset.members["classes_30d"] / dataset.members["plan"].map(
        {"flex": 4.0, "standard": 8.0, "unlimited": 14.0}
    )
    assert np.allclose(features["engagement"], expected_engagement)
    assert set(features["plan_code"].unique()) <= {0.0, 1.0, 2.0}
    assert set(features["channel_code"].unique()) <= {0.0, 1.0, 2.0, 3.0, 4.0}


def test_latest_snapshots_picks_one_row_per_member(dataset) -> None:  # type: ignore[no-untyped-def]
    latest = latest_snapshots(dataset.members)
    assert len(latest) == dataset.members["member_id"].nunique()
    assert not latest.duplicated("member_id").any()
    expected = dataset.members.groupby("member_id")["month"].max().to_dict()
    assert all(
        row.month == expected[row.member_id] for row in latest.itertuples(index=False)
    )


def test_missing_columns_are_rejected(dataset) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="missing required columns"):
        build_features(dataset.members.drop(columns=["app_logins_30d"]))


def test_unknown_categories_are_rejected(dataset) -> None:  # type: ignore[no-untyped-def]
    broken = dataset.members.copy()
    broken.loc[broken.index[0], "home_studio"] = "giza"
    with pytest.raises(ValueError, match="unknown values"):
        build_features(broken)


def test_empty_frame_is_rejected(dataset) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="no rows"):
        build_features(dataset.members.iloc[0:0])
