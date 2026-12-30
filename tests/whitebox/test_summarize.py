"""The headline numbers, on tables small enough to work out by hand."""

import numpy as np
import pandas as pd
import pytest
from summarize import Results, as_markdown, worth
from test_scores import table_of


def test_worth_reads_between_the_tested_counts():
    counts, errors = np.array([0, 5, 20]), np.array([80.0, 60, 40])
    assert worth(counts, errors, 60) == pytest.approx(5)
    assert worth(counts, errors, 50) == pytest.approx(np.sqrt(6 * 21) - 1)  # halfway on a log scale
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


def test_with_many_kitchens_whole_kitchens_are_redrawn():
    """Days of one kitchen resemble each other, so they must not count as independent."""
    parts = []
    for kitchen in range(4):
        off = 60.0 if kitchen % 2 else 20.0
        part = table_of({("closed", day, 5): {5: 40.0} for day in "abcdefgh"}
                        | {("own trays only", day, 5): {5: off} for day in "abcdefgh"})
        parts.append(part.assign(kitchen=kitchen))
    middle, low, high = Results(pd.concat(parts)).gap("closed", "own trays only", 5)
    assert (middle, low, high) == pytest.approx((0, -20, 20))


def test_tables_show_the_counts_that_were_tried():
    table = table_of({("both", "a", 1): {0: 9.6, 2: 5.0, 5: 3.2}, ("same guess", "a", 1): {0: 20.0}})
    table["inside"] = 0.8
    text = as_markdown(table)
    assert text.splitlines()[0] == "| Trays weighed | 0 | 5 |"
    assert "| **Practice and own trays** | 10 | 3 |" in text and "Transformer" not in text
    assert "| **Practice and own trays** | 80% | 80% |" in as_markdown(table, "inside", "{:.0%}", ["both"])
