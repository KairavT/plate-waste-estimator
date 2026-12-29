"""The adapting models against answers worked out another way."""

import numpy as np
import pytest
import torch

from plate_waste_estimator.adapt import Closed, Reader, alike, crps, looks


@pytest.fixture(params=[Closed, Reader])
def model(request):
    torch.manual_seed(0)
    model = request.param(features=6, size=4).eval()
    with torch.no_grad():  # a fresh model says about 0 g whatever it sees, which would hide mistakes
        if request.param is Reader:
            torch.nn.init.normal_(model.out[-1].weight, std=0.5)
            model.out[-1].bias[1] = 3
        else:
            torch.nn.init.normal_(model.varies, std=0.5)
            model.usual[-1] = 30
    return model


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
    surprise = (3 + missed @ torch.linalg.inv(expected) @ missed) / (3 + 7)
    wide = torch.sqrt(surprise * ((b @ spread * b).sum(-1) + model.error(mean) ** 2))
    found = model(seen, grams, new)
    assert torch.allclose(found[0], mean, atol=1e-6)
    assert torch.allclose(found[1], wide, atol=1e-4)


def test_own_trays_are_bayes_rule_too():
    """All trays written down as one big bell curve, and the weighed ones read off from its inverse."""
    torch.manual_seed(1)
    model = Closed(features=6, size=4).double().eval()
    with torch.no_grad():
        model.usual[-1] = 20
    photos = torch.cat([trays(5), trays(3, 1)]).double()
    grams = torch.rand(5, dtype=torch.float64) * 3
    points, look = model.points(photos).detach(), looks(photos.mean(1))
    root = (points @ model.varies).detach()
    joint = root @ root.T + alike(look, look, *model.own)
    noise = torch.diag(torch.cat([model.error(grams).detach() ** 2, torch.zeros(3)]))
    sure = torch.linalg.inv(joint + noise)
    left = torch.linalg.inv(sure[5:, 5:])
    missed = (grams - points[:5] @ model.usual).detach()
    mean = points[5:] @ model.usual - left @ sure[5:, :5] @ missed
    mean = torch.nn.functional.softplus(mean, beta=8)
    surprise = (3 + missed @ torch.linalg.inv((joint + noise)[:5, :5]) @ missed) / (3 + 5)
    wide = torch.sqrt(surprise * (left.diag() + model.error(mean) ** 2))
    found = model.adapt(points[:5], grams, points[5:], (look[:5], look[5:]))
    assert torch.allclose(found[0], mean, atol=1e-8) and torch.allclose(found[1], wide, atol=1e-8)
    assert not torch.allclose(found[0], model.adapt(points[:5], grams, points[5:])[0], atol=1e-2)


def test_trays_that_look_alike_go_together_more():
    a, b = torch.zeros(1, 4), torch.tensor([[0.0] * 4, [2.0] * 4, [99.0] * 4])
    found = alike(a, b, 1.5, 4.0, 0.5)[0]
    assert found.tolist() == pytest.approx([0.25 + 2.25, 0.25 + 2.25 * np.exp(-1), 0.25])


def test_looks_do_not_depend_on_how_strongly_photos_differ():
    whole = trays(7).mean(1)
    assert torch.allclose(looks(10 * whole), looks(whole), atol=1e-3)
    assert looks(whole).std(correction=0) == pytest.approx(1, abs=1e-3)
    assert torch.equal(looks(torch.zeros(3, 6)), torch.zeros(3, 6))


def test_own_trays_change_nothing_before_one_is_weighed():
    torch.manual_seed(2)
    model = Closed(features=6, size=4).eval()
    points, look = model.points(trays(4)), looks(trays(4).mean(1))
    plain = model.adapt(points[:0], torch.zeros(0), points)
    own = model.adapt(points[:0], torch.zeros(0), points, (look[:0], look))
    assert torch.equal(plain[0], own[0]) and (own[1] > plain[1]).all()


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


def test_weighed_trays_change_the_estimates(model):
    seen, new = trays(3), trays(4, 1)
    light, heavy = model(seen, torch.full((3,), 0.2), new)[0], model(seen, torch.full((3,), 5.0), new)[0]
    assert not torch.allclose(light, heavy, atol=1e-2)
