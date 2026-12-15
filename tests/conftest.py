from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest

from churnpulse.features import build_features
from churnpulse.model import ChurnBundle, MonthSplit, split_by_month, train_churn
from churnpulse.simulator import SimulationConfig, simulate_members, simulate_offer_experiment
from churnpulse.uplift import UpliftBundle, train_uplift

CONFIG = SimulationConfig(members=1500, months=18, seed=5, experiment_size=1500)


@dataclass
class Dataset:
    members: pd.DataFrame
    experiment: pd.DataFrame
    features: pd.DataFrame
    meta: pd.DataFrame
    split: MonthSplit
    experiment_features: pd.DataFrame


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    members = simulate_members(CONFIG)
    experiment = simulate_offer_experiment(members, CONFIG)
    features, meta = build_features(members)
    split = split_by_month(meta)
    experiment_features, _ = build_features(experiment)
    return Dataset(members, experiment, features, meta, split, experiment_features)


@pytest.fixture(scope="session")
def churn_bundle(dataset: Dataset) -> ChurnBundle:
    labels = dataset.meta["churn_next"].to_numpy(dtype=int)
    return train_churn(
        dataset.features[dataset.split.train],
        labels[dataset.split.train],
        dataset.features[dataset.split.validation],
        labels[dataset.split.validation],
        dataset.split,
        seed=5,
    )


@pytest.fixture(scope="session")
def uplift_bundle(dataset: Dataset) -> UpliftBundle:
    bundle, _ = train_uplift(
        dataset.experiment_features,
        dataset.experiment["retained_90d"].to_numpy(dtype=int),
        dataset.experiment["treatment"].to_numpy(dtype=int),
        seed=5,
    )
    return bundle
