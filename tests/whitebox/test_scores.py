"""The sums behind the results, on tables small enough to work out by hand."""

import numpy as np
import pandas as pd
import pytest
import score
import torch
from score import Tally, curves, load_kitchen

from plate_waste_estimator.adapt import Closed
from plate_waste_estimator.features import GRID
from plate_waste_estimator.trial import Kitchen


def test_each_day_is_scored_by_itself():
    tally = Tally(np.array(["a", "a", "b", "c"]))
    guess, actual = np.array([10.0, 20, 30]), np.array([20.0, 20, 60])
    tally.add((5, "m"), np.array([0, 1, 2]), guess, actual, np.array([5.0, 5, 100]))
    one, two = tally.table().to_dict("records")
    assert (one["day"], one["trays"], one["error"], one["total"]) == ("a", 2, 5, 0.25)
    assert one["inside"] == 0.5 and two["inside"] == 1 and one["width"] == pytest.approx(12.816)
    assert two["day"] == "b" and two["error"] == 30 and two["total"] == 0.5


def test_a_range_holds_what_is_less_than_its_reach_away():
    tally = Tally(np.array(["a"] * 4))
    tally.add((1, "m"), np.arange(4), np.zeros(4), np.array([4.0, 6.0, 6.5, 20]), np.full(4, 5.0))
    assert tally.table().inside.tolist() == [0.5]  # 5 g of spread reach 6.4 g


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


@pytest.fixture
def canteen(tmp_path, monkeypatch):
    """Six days with two trays each. The grams say which day and which photo a row belongs to."""
    days = np.repeat([f"2024-07-0{d}" for d in range(1, 7)], 2)
    parts = [pd.DataFrame({"block": days, "state": state, "grams": base + np.arange(12.0),
                           "pixels": 1.0}) for state, base in (("full", 100), ("left", 0))]
    trays = pd.concat(parts, ignore_index=True)
    patches = np.random.default_rng(0).normal(size=(24, GRID[0] * GRID[1], 4)).astype(np.float16)
    np.save(tmp_path / "flic.npy", patches)
    np.save(tmp_path / "flic_whole.npy", np.arange(24.0)[:, None])
    monkeypatch.setattr(score, "CACHE", tmp_path)
    monkeypatch.setattr(score, "flic", lambda: trays)


@pytest.mark.parametrize(("name", "grams"), [
    ("canteen-early", range(6)), ("canteen-late", range(6, 12)),
    ("canteen-early-full", range(100, 106)), ("canteen-late-full", range(106, 112))])
def test_a_kitchen_holds_the_right_days_and_photos(canteen, name, grams):
    """The late days are only for the final score, so none may turn up among the early ones."""
    kitchen = load_kitchen(name, {"closed-0": Closed(4, 3).eval()})
    assert kitchen.grams.tolist() == list(grams)
    assert kitchen.whole["full"][:, 0].tolist() == [g + 12 if g < 100 else g - 100 for g in grams]
    assert kitchen.points["closed-0"].shape == (6, 4) and kitchen.whole["short"].shape == (6, 4)


def test_every_method_gets_the_same_trays_and_one_more_at_a_time(monkeypatch):
    asked = []

    def spy(models, kitchen, seen, new, settings):
        asked.append((seen.tolist(), new.tolist()))
        return {"m": np.zeros(len(new))}, {}

    monkeypatch.setattr(score, "forecasts", spy)
    days = np.repeat(np.arange(6), 4)
    kitchen = Kitchen(np.ones(24), days, {}, {})
    table = score.score(kitchen, {}, {}, draws=3, tried=(0, 2, 5, 80))
    assert sorted(table.weighed.unique()) == [0, 2, 5]
    for first, second, third in zip(asked[::3], asked[1::3], asked[2::3]):
        assert first[1] == second[1] == third[1]
        assert first[0] == [] and third[0][:2] == second[0] and len(third[0]) == 5
        assert not set(days[third[0]]) & set(days[third[1]])
    assert len({str(trays) for trays, _ in asked[2::3]}) == 3


def test_scoring_twice_gives_the_same_numbers():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    points = torch.randn(24, 5)
    kitchen = Kitchen(rng.uniform(0, 300, 24), np.repeat(np.arange(6), 4),
                      dict.fromkeys(("short", "full"), points.numpy()), {"closed-0": points})
    settings = {"usual": 60, "factor": ["closed", 1], "own few": ["short", 0.3, 1],
                "own many": ["full", 0.1, None], "tuned": ["closed", 2, 0.01]}
    models = {"closed-0": Closed(6, 4).eval()}
    one, other = (score.score(kitchen, models, settings, 2) for _ in range(2))
    pd.testing.assert_frame_equal(one, other)
    assert set(one.weighed) == {0, 1, 2, 3, 5, 8, 12}
