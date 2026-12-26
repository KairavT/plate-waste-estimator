"""The sums behind the results, on tables small enough to work out by hand."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from score import Tally, curves
from summarize import Results, worth


def test_each_day_is_scored_by_itself():
    tally = Tally(np.array(["a", "a", "b", "c"]))
    guess, actual = np.array([10.0, 20, 30]), np.array([20.0, 20, 60])
    tally.add((5, "m"), np.array([0, 1, 2]), guess, actual, np.array([5.0, 5, 100]))
    one, two = tally.table().to_dict("records")
    assert (one["day"], one["trays"], one["error"], one["total"]) == ("a", 2, 5, 0.25)
    assert one["inside"] == 0.5 and two["inside"] == 1 and one["width"] == pytest.approx(12.816)
    assert two["day"] == "b" and two["error"] == 30 and two["total"] == 0.5


def test_tries_are_averaged_over_the_ones_that_guessed_the_day():
    tally = Tally(np.array(["a", "a", "b"]))
    tally.add((1, "m"), np.array([0, 1]), np.array([1.0, 1]), np.zeros(2))
    tally.add((1, "m"), np.array([0, 1]), np.array([3.0, 3]), np.zeros(2))
    tally.add((1, "m"), np.array([2]), np.array([9.0]), np.zeros(1))
    table = tally.table().set_index("day")
    assert table.error.to_dict() == {"a": 2, "b": 9} and table.trays.to_dict() == {"a": 2, "b": 1}


def table_of(errors):
    rows = [{"weighed": k, "method": name, "day": day, "trays": trays, "error": value}
            for (name, day, trays), row in errors.items() for k, value in row.items()]
    return pd.DataFrame(rows)


def test_big_days_count_for_more():
    table = table_of({("m", "a", 30): {1: 10.0}, ("m", "b", 10): {1: 50.0}})
    assert curves(table).loc[1, "m"] == 20


def test_worth_reads_between_the_tested_counts():
    counts, errors = np.array([0, 5, 20]), np.array([80.0, 60, 40])
    assert worth(counts, errors, 60) == pytest.approx(5)
    assert 5 < worth(counts, errors, 50) < 20
    assert worth(counts, errors, 90) == 0 and worth(counts, errors, 39) == np.inf


def test_headline_and_gap_on_days_that_all_agree():
    errors = {}
    for day in "abcd":
        errors["closed", day, 10] = {0: 70.0, 5: 40.0, 20: 35.0}
        errors["own trays only", day, 10] = {0: 80.0, 5: 60.0, 20: 40.0}
    results = Results(table_of(errors))
    assert results.headline("closed", 5) == pytest.approx((20, 20, 20))
    assert results.gap("closed", "own trays only", 5) == pytest.approx((20, 20, 20))


def test_days_that_disagree_give_a_wide_range():
    errors = {}
    for i, day in enumerate("abcdef"):
        errors["closed", day, 10] = {5: 40.0}
        errors["own trays only", day, 10] = {5: 40.0 + (30 if i % 2 else -30)}
    middle, low, high = Results(table_of(errors)).gap("closed", "own trays only", 5)
    assert middle == pytest.approx(0) and low < -10 and high > 10
