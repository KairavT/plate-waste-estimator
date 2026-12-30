"""The practice exercises and the training loop."""

import numpy as np
import pytest
import torch

from plate_waste_estimator.adapt import UNIT, Closed
from plate_waste_estimator.learn import exercise, plate_halls, practise


def test_exercises_never_weigh_a_tray_of_the_day_they_ask_about():
    days, long = 4, 10
    label = torch.arange(3 * 40).reshape(3, 40)  # every tray carries its own number
    patches = label[..., None, None].expand(3, 40, 2, 1).float()
    rng = torch.Generator().manual_seed(0)
    counts = set()
    for _ in range(60):
        seen, _, new, _ = exercise(patches, torch.ones(3, 40), days, rng, halls=2)
        counts.add(seen.shape[1])
        for hall in range(2):
            weighed = seen[hall, :, 0, 0].long().tolist()
            asked = new[hall, :, 0, 0].long().tolist()
            assert len({t // 40 for t in weighed + asked}) == 1
            assert len({t // long for t in asked}) == 1
            assert not {t // long for t in weighed} & {t // long for t in asked}
            assert len(set(weighed)) == len(weighed) and len(set(asked)) == len(asked)
            assert len(asked) == 6
    assert {0, 1, 18} <= counts


def test_exercises_lean_to_light_and_to_heavy_halls():
    grams = torch.arange(40.0).repeat(5, 1)
    patches = torch.zeros(5, 40, 2, 1)
    rng = torch.Generator().manual_seed(0)
    spread = []
    for tilt in (0, 20):
        means = [exercise(patches, grams, 1, rng, 5, tilt=tilt, scale=0)[3].mean(1) * UNIT
                 for _ in range(40)]
        spread.append(torch.cat(means).std().item())
    assert spread[1] > 3 * spread[0]


def test_free_photos_take_the_look_of_a_hall_away():
    """The same change of light in every photo of a hall must not change the exercise."""
    patches = torch.randn(3, 40, 5, 6)
    usual = patches.mean(2)
    shift = torch.randn(3, 1, 1, 6)
    one = exercise(patches, torch.ones(3, 40), 4, torch.Generator().manual_seed(5), 2, usual)
    other = exercise(patches + shift, torch.ones(3, 40), 4, torch.Generator().manual_seed(5), 2,
                     usual + shift[:, :, 0])
    for a, b in zip(one, other):
        assert torch.allclose(a, b, atol=1e-5)


def test_exercises_scale_a_whole_hall_at_once():
    """Every tray weighs 100 g, so within a hall all have to come out the same, and halls differ."""
    rng = torch.Generator().manual_seed(1)
    _, weighed, _, asked = exercise(torch.zeros(6, 40, 2, 1), torch.full((6, 40), 100.0), 4, rng, 6)
    assert torch.allclose(asked, asked[:, :1].expand_as(asked))
    assert torch.allclose(weighed, asked[:, :1].expand_as(weighed)) and asked[:, 0].std() > 0.2


def test_exercises_use_every_hall_once_at_most():
    label = torch.arange(6.0)[:, None, None, None].expand(6, 40, 2, 1)
    for seed in range(5):
        new = exercise(label, torch.ones(6, 40), 4, torch.Generator().manual_seed(seed), 4)[2]
        assert len(set(new[:, 0, 0, 0].tolist())) == 4


def test_halls_of_real_plates_have_a_menu_and_never_serve_a_held_out_plate():
    kinds, allowed = np.arange(600) % 20, np.arange(600) < 400
    rows = plate_halls(kinds, allowed, 30, 4, 10, np.random.default_rng(0))
    assert rows.shape == (30, 40) and allowed[rows].all()
    for hall in kinds[rows]:
        assert len(set(hall)) <= 10 and all(len(set(day)) <= 4 for day in hall.reshape(4, 10))
    assert len({tuple(sorted(set(hall))) for hall in kinds[rows]}) > 20
    assert all(len(set(day)) == 10 for hall in rows for day in hall.reshape(4, 10))


@pytest.fixture(scope="module")
def world():
    """Halls in which a tray weighs what its patches add up to, times a number of the hall's own."""
    rng = torch.Generator().manual_seed(0)
    patches = torch.randn(30, 24, 5, 6, generator=rng)
    heavy = torch.exp(0.7 * torch.randn(30, 1, generator=rng))
    grams = 100 * heavy * (2 + 0.3 * patches[..., 0].sum(-1)).clamp(0.05)
    return patches, grams


def trained(world, **changes):
    torch.manual_seed(0)
    options = {"steps": 120, "rate": 1e-2, "centred": False, "tilt": 0, "scale": 0, **changes}
    return practise(Closed(6, 4), *world, 4, **options)


def off(model, world, weighed):
    """Grams off on the later trays of halls it did practise in, which is enough to see it learn."""
    patches, grams = world
    with torch.inference_mode():
        mean, _ = model(patches[:, :weighed], grams[:, :weighed] / UNIT, patches[:, 12:])
    return (UNIT * mean - grams[:, 12:]).abs().mean().item()


def test_practice_teaches_to_use_the_weighed_trays(world):
    model = trained(world)
    assert not model.training
    assert off(model, world, 12) < 0.6 * off(model, world, 0)


def test_the_same_seed_trains_the_same_model(world):
    one, other = trained(world, steps=5), trained(world, steps=5)
    assert all(torch.equal(a, b) for a, b in zip(one.parameters(), other.parameters()))


def test_a_blind_model_is_never_shown_a_weighed_tray(world):
    shown = []

    class Watched(Closed):
        def forward(self, seen, grams, new):
            shown.append((seen.shape[1], grams.shape[1]))
            return super().forward(seen, grams, new)

    practise(Watched(6, 4), *world, 4, steps=10, blind=True)
    assert set(shown) == {(0, 0)}
    practise(Watched(6, 4), *world, 4, steps=10)
    assert len(set(shown)) > 2


def test_it_rests_in_proportion_to_its_work(world, monkeypatch):
    clock, naps, notes = iter(range(10_000)), [], []
    monkeypatch.setattr("time.monotonic", lambda: next(clock))
    monkeypatch.setattr("time.sleep", naps.append)
    practise(Closed(6, 4), *world, 4, steps=500, rest=0.5, note=lambda *n: notes.append(n))
    assert set(naps) == {0.5} and [step for step, _ in notes] == [500]


def test_a_very_short_try_works_too(world):
    for steps in (1, 10):
        practise(Closed(6, 4), *world, 4, steps=steps)
