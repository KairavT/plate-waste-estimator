import torch

from plate_waste_estimator.adapt import Closed
from plate_waste_estimator.pick import next_tray, spread_out


def setup():
    torch.manual_seed(3)
    model = Closed(features=6, size=4).eval()
    photos = torch.randn(12, 5, 6, generator=torch.Generator().manual_seed(4))
    with torch.inference_mode():
        return model, model.points(photos)


def ranges(model, points, weighed, grams, matter):
    """How uncertain the rest stays, leaving out the error no weighing can remove."""
    model.train()  # leaves surprises out, which the chooser cannot know about yet
    mean, spread = model.adapt(points[weighed], grams, points[matter])
    model.eval()
    return (spread**2 - model.error(mean) ** 2).sum().item()


def test_picks_the_tray_that_narrows_the_rest_the_most():
    """Against trying every tray. The weight itself is not known yet, so the current guess is used."""
    model, points = setup()
    can, matter = torch.arange(7), torch.arange(7, 12)
    weighed, grams = torch.tensor([], dtype=torch.long), torch.zeros(0)
    for _ in range(3):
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
