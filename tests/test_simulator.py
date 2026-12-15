from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from churnpulse.features import build_features
from churnpulse.schema import (
    EXPERIMENT_COLUMNS,
    MEMBERS_COLUMNS,
    validate_experiment,
    validate_members,
)
from churnpulse.simulator import (
    SimulationConfig,
    load_experiment,
    load_members,
    month_labels,
    simulate_members,
    simulate_offer_experiment,
    write_experiment,
    write_members,
)


@pytest.fixture(scope="module")
def small() -> pd.DataFrame:
    return simulate_members(SimulationConfig(members=300, months=12, seed=3))


def test_month_labels_roll_over_years() -> None:
    labels = month_labels(2024, 11, 4)
    assert labels == ["2024-11", "2024-12", "2025-01", "2025-02"]


def test_members_are_deterministic() -> None:
    first = simulate_members(SimulationConfig(members=200, months=10, seed=9))
    second = simulate_members(SimulationConfig(members=200, months=10, seed=9))
    pd.testing.assert_frame_equal(first, second)


def test_member_columns_and_uniqueness(small: pd.DataFrame) -> None:
    assert tuple(small.columns) == MEMBERS_COLUMNS
    assert not small.duplicated(["member_id", "month"]).any()
    assert small["churn_next"].isin([0, 1]).all()
    validate_members(small)


def test_churn_is_absorbing(small: pd.DataFrame) -> None:
    churned = small.loc[small["churn_next"] == 1, ["member_id", "month"]]
    for row in churned.itertuples(index=False):
        later = small.loc[
            (small["member_id"] == row.member_id) & (small["month"] > row.month)
        ]
        assert later.empty
    active = small.loc[small["churn_next"] == 0]
    assert not active.empty


def test_tenure_and_cohorts_are_consistent(small: pd.DataFrame) -> None:
    assert (small["tenure_months"] >= 0).all()
    assert (small["month"] >= small["signup_month"]).all()
    first = small.groupby("member_id")["tenure_months"].min()
    assert (first == 0).all()


def test_experiment_is_randomised_and_heterogeneous() -> None:
    config = SimulationConfig(members=1200, months=18, seed=11, experiment_size=1200)
    members = simulate_members(config)
    experiment = simulate_offer_experiment(members, config)
    validate_experiment(experiment)
    assert 0.4 < float(experiment["treatment"].mean()) < 0.6
    assert 0.02 < float(experiment["true_uplift"].mean()) < 0.20
    assert float(experiment["true_uplift"].std()) > 0.01
    assert experiment["retained_90d"].isin([0, 1]).all()
    assert tuple(experiment.columns) == EXPERIMENT_COLUMNS


def test_experiment_requires_both_arms() -> None:
    config = SimulationConfig(members=400, months=12, seed=4)
    members = simulate_members(config)
    experiment = simulate_offer_experiment(members, config)
    broken = experiment.copy()
    broken["treatment"] = 1
    with pytest.raises(ValueError, match="both"):
        validate_experiment(broken)


def test_dataset_validation_errors(small: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_members(small.drop(columns=["plan"]))
    bad = small.copy()
    bad.loc[bad.index[0], "plan"] = "platinum"
    with pytest.raises(ValueError, match="unknown values"):
        validate_members(bad)
    empty = small.iloc[0:0]
    with pytest.raises(ValueError, match="no rows"):
        validate_members(empty)


def test_write_and_load_round_trip(small: pd.DataFrame, tmp_path: Path) -> None:
    config = SimulationConfig(members=300, months=12, seed=3)
    experiment = simulate_offer_experiment(small, config)
    members_path = write_members(small, tmp_path / "members.csv")
    experiment_path = write_experiment(experiment, tmp_path / "experiment.csv")
    loaded_members = load_members(members_path)
    loaded_experiment = load_experiment(experiment_path)
    assert len(loaded_members) == len(small)
    assert len(loaded_experiment) == len(experiment)
    assert tuple(loaded_members.columns) == MEMBERS_COLUMNS
    assert tuple(loaded_experiment.columns) == EXPERIMENT_COLUMNS


def test_shipped_examples_are_usable() -> None:
    root = Path(__file__).resolve().parents[1] / "examples"
    members = load_members(root / "members-sample.csv")
    experiment = load_experiment(root / "experiment-sample.csv")
    validate_members(members)
    validate_experiment(experiment)
    features, meta = build_features(members)
    assert len(features) == len(meta) == len(members)
    experiment_features, _ = build_features(experiment)
    assert len(experiment_features) == len(experiment)


def test_configuration_guards() -> None:
    with pytest.raises(ValueError):
        simulate_members(SimulationConfig(members=50))
    with pytest.raises(ValueError):
        simulate_members(SimulationConfig(months=3))
