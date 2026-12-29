"""The map of where the grams are, learned from nothing but the weight of whole plates."""

import numpy as np
import pytest
import torch

from plate_waste_estimator.density import GramsMap, fit, grams_map, later_days, stand
from plate_waste_estimator.features import GRID


def test_held_out_days_come_last_and_are_never_split():
    blocks = np.array(["a"] * 5 + ["b"] * 3 + ["c"] * 2 + ["a"])
    later = later_days(blocks, share=0.3)
    assert set(blocks[later]) & set(blocks[~later]) == set()
    assert later.sum() >= 0.3 * len(blocks) - 1 and "a" not in blocks[later]


def test_the_camera_stand_is_the_edge_of_the_photo():
    edge = stand().reshape(GRID)
    assert edge[0].all() and edge[-1].all() and edge[:, :5].all() and edge[:, -1].all()
    assert not edge[1:-1, 5:-1].any()


@pytest.fixture(scope="module")
def plates():
    """Food is 1 in the first feature and weighs 4 g per patch. Every plate also holds 60 g that do not
    show, and the stand looks a little like food, so a careless map would put them there."""
    rng = np.random.default_rng(0)
    patches = rng.normal(0, 0.1, (200, GRID[0] * GRID[1], 4)).astype(np.float32)
    inside = np.flatnonzero(~stand())
    food = np.zeros(patches.shape[:2], bool)
    for row, count in zip(food, rng.integers(20, 150, 200)):
        row[rng.choice(inside, count, replace=False)] = True
    patches[..., 0] += food
    patches[:, stand(), 0] += 0.6
    patches[:, stand(), 1] += 1
    return patches, food, 60 + 4.0 * food.sum(axis=1)


def test_the_map_finds_the_food_from_plate_weights_alone(plates):
    patches, food, grams = plates
    model = fit(patches[:160], grams[:160], epochs=25, batch=16, rate=3e-3)
    found = grams_map(model, patches[160:], batch=7)
    assert found.shape == (40, GRID[0] * GRID[1]) and (found >= 0).all()
    assert np.abs(found.sum(axis=1) - grams[160:]).mean() < 0.15 * grams.mean()
    assert found[food[160:]].mean() > 5 * found[~food[160:]].mean()
    assert found[:, stand()].sum(axis=1).mean() < 0.001 * grams.mean()


def test_every_patch_gets_a_weight_of_its_own():
    torch.manual_seed(0)
    model, patches = GramsMap(4), np.random.default_rng(1).normal(size=(3, 10, 4))
    whole, one = grams_map(model, patches), grams_map(model, patches[:, 4:5])
    assert np.allclose(whole[:, 4:5], one, atol=1e-6)
