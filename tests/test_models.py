"""The adapting models against answers worked out another way."""

import numpy as np
import pytest
import torch

from plate_waste_estimator.adapt import UNIT, Closed, Reader, crps
from plate_waste_estimator.features import GRID, halve
from plate_waste_estimator.learn import exercise


@pytest.fixture(params=[Closed, Reader])
def model(request):
    torch.manual_seed(0)
    return request.param(features=6, size=4).eval()


def trays(count, seed=0):
    return torch.randn(count, 5, 6, generator=torch.Generator().manual_seed(seed))


def test_closed_form_is_bayes_rule():
    """Same numbers as updating the weights themselves, the way a textbook does it."""
    torch.manual_seed(1)
    model = Closed(features=6, size=4).double().eval()
    seen, new = trays(7).double(), trays(3, 1).double()
    grams = torch.rand(7, dtype=torch.float64) * 3
    a, b = model.points(seen), model.points(new)
    prior = torch.linalg.inv(model.varies @ model.varies.T)
    sure = torch.diag(1 / model.error(grams) ** 2)
    spread = torch.linalg.inv(prior + a.T @ sure @ a)
    weights = spread @ (prior @ model.usual + a.T @ sure @ grams)
    mean = torch.nn.functional.softplus(b @ weights, beta=8)
    missed = grams - a @ model.usual
    expected = a @ model.varies @ model.varies.T @ a.T + torch.diag(model.error(grams) ** 2)
    surprise = (10 + missed @ torch.linalg.inv(expected) @ missed) / (10 + 7)
    wide = torch.sqrt(surprise * ((b @ spread * b).sum(-1) + model.error(mean) ** 2))
    found = model(seen, grams, new)
    assert torch.allclose(found[0], mean, atol=1e-6)
    assert torch.allclose(found[1], wide, atol=1e-4)


def test_order_of_weighed_trays_does_not_matter(model):
    seen, new, grams = trays(6), trays(4, 1), torch.rand(6)
    order = torch.tensor([3, 0, 5, 1, 4, 2])
    for one, other in zip(model(seen, grams, new), model(seen[order], grams[order], new)):
        assert torch.allclose(one, other, atol=1e-4)


def test_new_trays_do_not_affect_each_other(model):
    seen, new, grams = trays(3), trays(4, 1), torch.rand(3)
    together = model(seen, grams, new)
    for i in range(4):
        apart = model(seen, grams, new[i : i + 1])
        assert torch.allclose(together[0][i], apart[0][0], atol=1e-4)


def test_works_before_anything_is_weighed(model):
    mean, spread = model(trays(0), torch.zeros(0), trays(4))
    assert mean.shape == (4,) and (mean >= 0).all() and (spread > 0).all()


def test_batches_match_one_kitchen_at_a_time(model):
    seen, new = torch.stack([trays(5, 2), trays(5, 3)]), torch.stack([trays(3, 4), trays(3, 5)])
    grams = torch.rand(2, 5)
    mean, spread = model(seen, grams, new)
    for i in range(2):
        one = model(seen[i], grams[i], new[i])
        assert torch.allclose(mean[i], one[0], atol=1e-4)
        assert torch.allclose(spread[i], one[1], atol=1e-3)


def test_surprising_trays_widen_every_range():
    torch.manual_seed(2)
    model = Closed(features=6, size=4).eval()
    seen, new = trays(6), trays(4, 1)
    fitting = model(seen, torch.zeros(6), seen)[0].detach()
    calm, shocked = model(seen, fitting, new)[1], model(seen, fitting + 20 * torch.rand(6), new)[1]
    assert (shocked > 1.5 * calm).all()


def test_weighing_more_never_widens_the_closed_range():
    """Leaving surprises aside, which is what the model does while it practises."""
    torch.manual_seed(2)
    model = Closed(features=6, size=4).train()
    seen, new, grams = model.points(trays(9)), model.points(trays(5, 1)), torch.zeros(9)
    root = new @ model.varies
    before = (root**2).sum(-1)
    for k in range(1, 10):
        mean, spread = model.adapt(seen[:k], grams[:k], new)
        left = spread**2 - model.error(mean) ** 2
        assert (left <= before + 1e-4).all()
        before = left


def test_description_adds_up_over_a_tray(model):
    a, b = trays(1)[0], trays(1, 1)[0]
    whole = model.describe(torch.cat([a, b]))
    assert torch.allclose(whole, model.describe(a) + model.describe(b), atol=1e-5)


def test_crps_matches_a_simulation():
    draws = np.random.default_rng(0).normal(2.0, 0.7, (2, 200_000))
    expected = np.abs(draws[0] - 3.1).mean() - 0.5 * np.abs(draws[0] - draws[1]).mean()
    found = crps(torch.tensor(2.0), torch.tensor(0.7), torch.tensor(3.1)).item()
    assert found == pytest.approx(expected, abs=0.005)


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


def test_halving_averages_neighbouring_patches():
    rows, columns = GRID
    grid = torch.arange(rows * columns * 3.0).reshape(rows, columns, 3)
    small = halve(grid.reshape(1, rows * columns, 3))[0].reshape(rows // 2, columns // 2, 3)
    for r, c in ((0, 0), (4, 7), (rows // 2 - 1, columns // 2 - 1)):
        assert torch.allclose(small[r, c], grid[2 * r : 2 * r + 2, 2 * c : 2 * c + 2].mean((0, 1)))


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
