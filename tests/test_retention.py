from __future__ import annotations

import pytest

from churnpulse.retention import cohort_retention


def test_cohort_matrix_structure(dataset) -> None:  # type: ignore[no-untyped-def]
    matrix = cohort_retention(dataset.members, max_offsets=13)
    assert matrix["max_offsets"] == 13
    assert len(matrix["cohorts"]) == dataset.members["signup_month"].nunique()
    for cohort in matrix["cohorts"]:
        assert len(cohort["retention"]) == 13
        assert cohort["size"] > 0
        assert cohort["retention"][0] == pytest.approx(1.0)
        for value in cohort["retention"]:
            assert value is None or 0.0 <= value <= 1.0


def test_retention_is_non_increasing(dataset) -> None:  # type: ignore[no-untyped-def]
    matrix = cohort_retention(dataset.members, max_offsets=13)
    for cohort in matrix["cohorts"]:
        values = [value for value in cohort["retention"] if value is not None]
        assert values == sorted(values, reverse=True)


def test_null_cells_mark_censored_history(dataset) -> None:  # type: ignore[no-untyped-def]
    matrix = cohort_retention(dataset.members, max_offsets=13)
    last = matrix["cohorts"][-1]
    assert last["retention"][1] is None
    assert last["retention"][0] == pytest.approx(1.0)
    earliest = matrix["cohorts"][0]
    assert earliest["retention"][6] is not None


def test_summary_values(dataset) -> None:  # type: ignore[no-untyped-def]
    matrix = cohort_retention(dataset.members, max_offsets=13)
    assert 0 < matrix["summary"]["month_1"] < 1
    assert matrix["summary"]["month_1"] > matrix["summary"]["month_3"]
    assert matrix["summary"]["month_3"] > matrix["summary"]["month_6"]


def test_offsets_validation(dataset) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="max_offsets"):
        cohort_retention(dataset.members, max_offsets=0)
