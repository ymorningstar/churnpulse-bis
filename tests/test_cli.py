from __future__ import annotations

import json
from pathlib import Path

import pytest

from churnpulse.cli import main


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("cli")
    members = root / "members.csv"
    experiment = root / "experiment.csv"
    churn = root / "churn.joblib"
    uplift = root / "uplift.joblib"
    report = root / "report.html"
    assert main(
        [
            "generate",
            "--out",
            str(members),
            "--experiment-out",
            str(experiment),
            "--members",
            "600",
            "--months",
            "14",
            "--seed",
            "4",
            "--json",
        ]
    ) == 0
    assert main(["train", "--data", str(members), "--model", str(churn), "--seed", "4", "--json"]) == 0
    assert main(
        [
            "uplift",
            "train",
            "--experiment",
            str(experiment),
            "--model",
            str(uplift),
            "--seed",
            "4",
            "--json",
        ]
    ) == 0
    return {
        "members": members,
        "experiment": experiment,
        "churn": churn,
        "uplift": uplift,
        "report": report,
    }


def test_generate_and_train_outputs(workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert main(["train", "--data", str(workspace["members"]), "--model", str(workspace["churn"]), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["test"]["average_precision"] >= 0
    assert 0 < payload["validation"]["threshold"] < 1
    assert payload["split"]["counts"]["test"]["rows"] > 0


def test_evaluate_and_retention(workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert main(
        ["evaluate", "--data", str(workspace["members"]), "--model", str(workspace["churn"]), "--json"]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "top_decile" in payload["test"]
    capsys.readouterr()
    assert main(
        ["retention", "--data", str(workspace["members"]), "--cohorts", "3", "--json"]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["cohorts"]) == 3
    assert payload["summary"]["month_1"] is not None


def test_uplift_evaluate_and_roi(workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert main(
        [
            "uplift",
            "evaluate",
            "--experiment",
            str(workspace["experiment"]),
            "--model",
            str(workspace["uplift"]),
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert 0 <= payload["evaluation"]["qini_auc"] <= 1
    capsys.readouterr()
    assert main(
        [
            "roi",
            "--data",
            str(workspace["members"]),
            "--churn-model",
            str(workspace["churn"]),
            "--uplift-model",
            str(workspace["uplift"]),
            "--max-members",
            "50",
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["targeted"] > 0
    assert payload["targeted"] <= 50
    assert len(payload["policies"]) == 3
    assert len(payload["sensitivity"]) == 12


def test_report_and_errors(workspace: dict[str, Path], capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert main(
        [
            "report",
            "--data",
            str(workspace["members"]),
            "--experiment",
            str(workspace["experiment"]),
            "--churn-model",
            str(workspace["churn"]),
            "--uplift-model",
            str(workspace["uplift"]),
            "--out",
            str(workspace["report"]),
            "--json",
        ]
    ) == 0
    payload = json.loads(capsys.readouterr().out)
    assert Path(payload["report"]).exists()
    capsys.readouterr()
    assert main(["evaluate", "--data", "missing.csv", "--model", "missing.joblib"]) == 2
    assert "error:" in capsys.readouterr().err
    capsys.readouterr()
    assert main(["retention", "--data", str(workspace["members"]), "--cohorts", "0"]) == 2
    assert "--cohorts" in capsys.readouterr().err
