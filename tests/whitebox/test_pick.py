import numpy as np
import pytest
import torch

from plate_waste_estimator.adapt import Closed
from plate_waste_estimator.pick import light_to_heavy, next_tray, spread_out


def setup(seed=3):
    torch.manual_seed(seed)
    model = Closed(features=6, size=4).eval()
    torch.nn.init.normal_(model.varies, std=10)  # so that a few weighings teach a lot
    photos = torch.randn(12, 5, 6, generator=torch.Generator().manual_seed(4))
    with torch.inference_mode():
        return model, model.points(photos)


def ranges(model, points, weighed, grams, matter):
    """How uncertain the rest stays, leaving out the error no weighing can remove."""
    model.train()  # leaves surprises out, which the chooser cannot know about yet
    mean, spread = model.adapt(points[weighed], grams, points[matter])
    model.eval()
    return (spread**2 - model.error(mean) ** 2).sum().item()


@pytest.mark.parametrize("seed", range(4))
def test_picks_the_tray_that_narrows_the_rest_the_most(seed):
    """Against trying every tray. The weight itself is not known yet, so the current guess is used."""
    model, points = setup(seed)
    can, matter = torch.arange(7), torch.arange(7, 12)
    weighed, grams = torch.tensor([], dtype=torch.long), torch.zeros(0)
    for _ in range(5):
        chosen = next_tray([model], [points], weighed, grams, can, matter)
        with torch.inference_mode():
            guess = model.adapt(points[weighed], grams, points)[0]
            left = {i: ranges(model, points, torch.cat([weighed, torch.tensor([i])]),
                              torch.cat([grams, guess[i : i + 1]]), matter)
                    for i in range(7) if i not in weighed.tolist()}
        assert left[chosen] <= min(left.values()) + 1e-3
        weighed = torch.cat([weighed, torch.tensor([chosen])])
        grams = torch.cat([grams, guess[chosen : chosen + 1]])


def test_never_asks_for_the_same_tray_twice():
    model, points = setup()
    weighed, everything = [], torch.arange(12)
    for _ in range(12):
        known = torch.tensor(weighed, dtype=torch.long)
        weighed.append(next_tray([model], [points], known, torch.ones(len(weighed)), everything, everything))
    assert sorted(weighed) == list(range(12))


def test_spread_out_covers_the_range_from_the_start():
    assert spread_out(8)[:4] == [4, 2, 6, 1] and spread_out(1) == [0] and spread_out(0) == []
    for count in range(40):
        assert sorted(spread_out(count)) == list(range(count))


def test_a_middle_tray_comes_first_then_a_light_and_a_heavy_one():
    guess = np.array([50, 10, 80, 20, 70, 30, 60, 40.0])
    assert guess[light_to_heavy(guess)].tolist()[:4] == [50, 30, 70, 20]


def test_several_copies_choose_together():
    """The second copy sees no difference between trays, so the first one has to decide."""
    model, points = setup()
    nothing, everything = torch.zeros(0, dtype=torch.long), torch.arange(12)
    alone = next_tray([model], [points], nothing, torch.zeros(0), everything, everything)
    flat = points[:1].expand(12, -1)
    assert next_tray([model, model], [flat, points], nothing, torch.zeros(0), everything,
                     everything) == alone
