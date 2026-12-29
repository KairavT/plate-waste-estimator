"""The ways of choosing which trays to weigh."""

import numpy as np
import pytest
import torch
from pick_trays import MOST, WAYS, order_of_weighing, race

from plate_waste_estimator.adapt import Closed
from plate_waste_estimator.trial import Kitchen


@pytest.fixture
def hall():
    torch.manual_seed(0)
    models = {f"closed-{i}": Closed(6, 4).eval() for i in range(2)}
    photos = torch.randn(40, 5, 6)
    with torch.inference_mode():
        points = {name: model.points(photos) for name, model in models.items()}
    grams = np.random.default_rng(0).uniform(0, 300, 40)
    return models, Kitchen(grams, np.repeat(np.arange(8), 5), {}, points)


def order(way, hall, pool, grams=None):
    models, kitchen = hall
    guess = np.arange(40.0)
    return order_of_weighing(way, list(models.values()), list(kitchen.points.values()),
                             kitchen.grams if grams is None else grams, pool, guess,
                             np.random.default_rng(1)).tolist()


@pytest.mark.parametrize("way", WAYS)
def test_only_trays_that_can_be_weighed_and_none_twice(way, hall):
    for pool in (np.arange(5, 11), np.arange(3, 35)):
        found = order(way, hall, pool)
        assert len(found) == len(set(found)) == min(MOST, len(pool)) and set(found) <= set(pool)


def test_each_way_does_what_its_name_says(hall):
    pool = np.arange(10, 21)
    assert order("fullest first", hall, pool) == list(range(20, 9, -1))
    assert order("light to heavy", hall, pool)[:3] == [15, 12, 18]
    assert order("as they come", hall, pool) not in (sorted(pool), sorted(pool)[::-1])


def test_the_chooser_knows_only_what_was_weighed(hall):
    """The first choice cannot depend on any weight, and the third only on those of the first two."""
    pool, grams = np.arange(30), hall[1].grams
    chosen = order("most telling", hall, pool)
    other = np.full(40, 9999.0)
    other[chosen[:2]] = grams[chosen[:2]]
    assert order("most telling", hall, pool, other)[:3] == chosen[:3]


def test_the_chooser_does_use_what_was_weighed(hall):
    light, heavy = (order("most telling", hall, np.arange(30), np.full(40, g)) for g in (0.0, 3000.0))
    assert light[0] == heavy[0] and light != heavy


def test_the_race_scores_every_way_on_the_same_trays(hall):
    models, kitchen = hall
    table = race(kitchen, models, draws=2)
    assert set(table.method) == set(WAYS)
    trays = table.pivot_table(index="day", columns=["method", "weighed"], values="trays")
    assert (trays.nunique(axis=1) == 1).all() and table.error.notna().all()
