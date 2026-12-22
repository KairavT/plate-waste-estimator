"""The simple methods against answers worked out by hand, and the race rules."""

import numpy as np
import pytest
import torch
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

from plate_waste_estimator.adapt import Closed
from plate_waste_estimator.rivals import alone, fine_tuned, one_factor, same_guess
from plate_waste_estimator.trial import Kitchen, Tuned, describe, draw, forecasts, prepare


def test_same_guess_is_the_middle_tray():
    assert same_guess(np.array([1.0, 50, 9]), 2, 70).tolist() == [9, 9]
    assert same_guess(np.array([]), 2, 70).tolist() == [70, 70]


def test_one_factor_goes_from_no_change_to_what_the_scale_says():
    first, new = np.full(1000, 100.0), np.array([10.0, 20.0])
    assert one_factor(first[:0], np.array([]), new, 1).tolist() == [10, 20]
    assert one_factor(first, first * 3, new, 1) == pytest.approx([30, 60], rel=0.01)
    once = one_factor(first[:1], first[:1] * 3, new, 1)
    assert once == pytest.approx([20, 40], rel=0.01)  # one tray against a trust of one: halfway


def test_curve_on_own_trays_matches_a_library():
    rng = np.random.default_rng(0)
    seen, new, grams = rng.normal(size=(9, 5)), rng.normal(size=(4, 5)), rng.uniform(50, 90, 9)
    scale, bend, stiff = seen.std() + 1e-6, 2.0, 0.3
    kernel = RBF(np.sqrt(bend * 5 / 2)) + WhiteKernel(stiff)
    model = GaussianProcessRegressor(kernel, optimizer=None)
    model.fit((seen - seen.mean(0)) / scale, grams - grams.mean())
    expected = model.predict((new - seen.mean(0)) / scale) + grams.mean()
    assert alone(seen, grams, new, stiff, bend) == pytest.approx(expected, rel=1e-6)


def test_fine_tuning_moves_towards_the_weighed_trays_and_leaves_the_model_alone():
    torch.manual_seed(0)
    model = Closed(features=6, size=4).eval()
    seen, new = torch.randn(8, 5, 6), torch.randn(3, 5, 6)
    before = model.usual.detach().clone()
    grams = np.full(8, 250.0)
    start = fine_tuned(model, seen, grams, seen, 0, 0.03)
    after = fine_tuned(model, seen, grams, seen, 200, 0.03)
    assert np.abs(after - grams).mean() < np.abs(start - grams).mean()
    assert torch.equal(model.usual, before)
    assert fine_tuned(model, seen[:0], grams[:0], new, 50, 0.03) == pytest.approx(
        fine_tuned(model, seen, grams, new, 0, 0.03))


def test_weighed_and_guessed_trays_are_never_from_the_same_day():
    days = np.repeat(np.arange(7), 6)
    for seed in range(40):
        seen, new = draw(days, 9, np.random.default_rng(seed))
        assert len(set(seen)) == 9 and not set(days[seen]) & set(days[new])


def test_no_method_can_see_the_weights_it_is_asked_for():
    """Changing the grams of the unseen trays must change no forecast."""
    torch.manual_seed(1)
    models = {"blind-0": Closed(6, 4).eval(), "closed-0": Closed(6, 4).eval()}
    rng = np.random.default_rng(2)
    patches = rng.normal(size=(24, 5, 6)).astype(np.float32)
    days, grams = np.repeat(np.arange(4), 6), rng.uniform(0, 300, 24)
    settings = {"usual": 60, "factor": ["blind", 1], "own few": ["short", 0.3, 1],
                "own many": ["full", 0.3, None], "tuned": ["closed", 5, 0.01]}
    seen, new = draw(days, 5, rng)
    other = grams.copy()
    other[new] = 9999
    points = describe(models, patches)
    results = [forecasts(models, Kitchen(g, days, dict.fromkeys(("short", "full"),
                                         patches.mean(axis=1)), points,
                                         np.arange(24.0)), seen, new, settings)[0]
               for g in (grams, other)]
    assert set(results[0]) == {"same guess", "no weighing", "one factor", "own trays only",
                               "fine-tuned", "outlined by hand", "closed"}
    for name in results[0]:
        assert np.array_equal(results[0][name], results[1][name]), name


def test_looking_descriptions_up_equals_reading_the_photos():
    torch.manual_seed(1)
    model = Closed(6, 4).eval()
    patches = torch.randn(9, 5, 6)
    lookup = Tuned(model, describe({"m": model}, patches.numpy())["m"])
    seen, new, grams = np.array([1, 4, 6]), np.array([0, 2]), np.array([20.0, 90, 40])
    assert fine_tuned(lookup, seen, grams, new, 20, 0.01) == pytest.approx(
        fine_tuned(model, patches[seen], grams, patches[new], 20, 0.01), rel=1e-4)


def test_the_look_of_a_room_makes_no_difference():
    """A warmer light or another table in every photo is taken off, and what is on the trays stays."""
    patches = torch.randn(7, 24 * 32, 5)
    room = 3 * torch.randn(5)
    assert torch.allclose(prepare(patches + room), prepare(patches), atol=1e-4)
    assert prepare(patches).std() > 0.4
