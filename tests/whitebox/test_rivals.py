"""The simple methods against answers worked out by hand."""

import numpy as np
import pytest
import torch
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

from plate_waste_estimator.adapt import Closed
from plate_waste_estimator.rivals import alone, fine_tuned, one_factor, same_guess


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


def test_own_trays_only_never_guesses_less_than_nothing():
    seen, grams = np.array([[1.0, 0], [2, 1], [3, 0]]), np.array([200.0, 100, 0])
    straight = alone(seen, grams, np.array([[9.0, 0], [0, 0]]), 0.01)
    assert straight[0] == 0 and straight[1] > 200
