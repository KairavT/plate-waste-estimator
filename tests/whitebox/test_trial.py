"""The rules of the race between the methods."""

import numpy as np
import pytest
import torch

from plate_waste_estimator.adapt import Closed, Reader, looks
from plate_waste_estimator.rivals import alone, fine_tuned
from plate_waste_estimator.trial import (
    FEW,
    Kitchen,
    Tuned,
    adapted,
    blind_estimate,
    describe,
    draw,
    first_estimate,
    forecasts,
    prepare,
)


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
                               "fine-tuned", "outlined by hand", "closed", "both"}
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


def test_half_of_the_days_are_for_weighing():
    days = np.repeat(np.arange(7), 6)
    seen, new = draw(days, 99, np.random.default_rng(0))
    assert len(seen) == 18 and len(new) == 24
    every = {tuple(sorted(set(days[draw(days, 99, np.random.default_rng(s))[0]]))) for s in range(20)}
    assert len(every) > 5


@pytest.fixture
def place():
    """A kitchen with 30 trays, two copies of each model and settings to tell the methods apart."""
    torch.manual_seed(3)
    models = {f"{kind}-{i}": (Reader if kind == "reader" else Closed)(6, 4).eval()
              for i in range(2) for kind in ("blind", "closed", "reader")}
    rng = np.random.default_rng(4)
    patches = rng.normal(size=(30, 5, 6)).astype(np.float32)
    whole = {"short": patches.mean(axis=1), "full": patches[:, 0]}
    kitchen = Kitchen(rng.uniform(50, 300, 30), np.repeat(np.arange(5), 6), whole,
                      describe(models, patches, batch=7), rng.uniform(1, 9, 30))
    settings = {"usual": 60, "factor": ["closed", 1], "own few": ["short", 0.3, 1],
                "own many": ["full", 0.1, None], "tuned": ["closed", 5, 0.01]}
    return models, kitchen, settings


def test_batches_do_not_change_a_description(place):
    models, _, _ = place
    patches = np.random.default_rng(4).normal(size=(9, 5, 6)).astype(np.float32)
    one, other = describe(models, patches, batch=2), describe(models, patches, batch=99)
    assert all(torch.allclose(one[name], other[name], atol=1e-5) for name in models)


def test_own_trays_take_the_right_settings_for_few_and_for_many(place):
    models, kitchen, settings = place
    new = np.arange(24, 30)
    for count, kind, shape in ((1, None, None), (2, "short", (0.3, 1)), (FEW, "short", (0.3, 1)),
                               (FEW + 1, "full", (0.1, None))):
        seen = np.arange(count)
        found = forecasts(models, kitchen, seen, new, settings)[0]["own trays only"]
        if kind is None:
            assert found == pytest.approx(np.full(6, kitchen.grams[0]))
        else:
            whole = kitchen.whole[kind]
            assert found == pytest.approx(alone(whole[seen], kitchen.grams[seen], whole[new], *shape))


def test_outlines_weigh_the_same_everywhere_on_a_tray(place):
    models, kitchen, settings = place
    kitchen.grams = 7 * kitchen.pixels
    seen, new = np.arange(3), np.arange(24, 30)
    found = forecasts(models, kitchen, seen, new, settings)[0]["outlined by hand"]
    assert found == pytest.approx(kitchen.grams[new])
    kitchen.pixels = np.zeros(30)  # only empty trays weighed, so there is nothing to go by
    out = forecasts(models, kitchen, seen, new, settings)[0]
    assert np.array_equal(out["outlined by hand"], out["same guess"])
    kitchen.pixels = None
    assert "outlined by hand" not in forecasts(models, kitchen, seen, new, settings)[0]


def test_copies_are_averaged_and_their_disagreement_widens_the_range(place):
    models, kitchen, settings = place
    seen, new = np.arange(4), np.arange(24, 30)
    means, spreads = forecasts(models, kitchen, seen, new, settings)
    assert set(spreads) == {"both", "closed", "reader"}
    look = looks(torch.as_tensor(kitchen.whole["short"]))
    for name, own in (("closed", None), ("both", look)):
        parts = [adapted(models[f"closed-{i}"], kitchen.points[f"closed-{i}"], seen,
                         kitchen.grams[seen], new, own) for i in range(2)]
        middle = (parts[0][0] + parts[1][0]) / 2
        assert means[name] == pytest.approx(middle)
        variance = sum(s**2 + (m - middle) ** 2 for m, s in parts) / 2
        assert spreads[name] == pytest.approx(np.sqrt(variance), rel=1e-5)
    assert np.abs(means["both"] - means["closed"]).max() > 1


def test_no_weighing_is_the_model_before_anything_is_weighed(place):
    models, kitchen, settings = place
    new = np.arange(24, 30)
    both = [blind_estimate(models[f"closed-{i}"], kitchen.points[f"closed-{i}"]) for i in range(2)]
    assert first_estimate(models, kitchen.points, "closed") == pytest.approx(np.mean(both, axis=0))
    for count in (0, 6):
        out = forecasts(models, kitchen, np.arange(count), new, settings)[0]
        assert out["no weighing"] == pytest.approx(np.mean(both, axis=0)[new])
    nothing = forecasts(models, kitchen, np.arange(0), new, settings)[0]
    assert nothing["one factor"] == pytest.approx(nothing["no weighing"])
    for name in ("closed", "both"):
        assert nothing[name] == pytest.approx(nothing["no weighing"], rel=1e-5)
