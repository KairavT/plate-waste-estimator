"""Try every method in a kitchen it has not seen: weigh k trays on some days, guess other days."""

from dataclasses import dataclass

import numpy as np
import torch

from plate_waste_estimator.adapt import UNIT, looks
from plate_waste_estimator.features import halve
from plate_waste_estimator.rivals import alone, fine_tuned, one_factor, same_guess

FEW = 8


@dataclass
class Kitchen:
    """One place. `points` holds each trained model's description of every photo, and `whole` the
    average patch of every photo, once in short and once in full."""

    grams: np.ndarray
    days: np.ndarray
    whole: dict
    points: dict
    pixels: np.ndarray | None = None


def prepare(patches):
    """Patches of all photos of one kitchen, without what they have in common.

    That is the look of the room, the camera and the trays. It takes photos but no weighing."""
    small = halve(torch.as_tensor(np.asarray(patches), dtype=torch.float32))
    return small - small.mean((0, 1))


def describe(models, patches, batch=64):
    """Each model's description of each photo: one array per model. `patches` is from `prepare`."""
    out = {}
    for name, model in models.items():
        device = next(model.parameters()).device
        with torch.inference_mode():
            out[name] = torch.cat([
                model.points(torch.as_tensor(np.asarray(patches[i : i + batch]), dtype=torch.float32,
                                             device=device)).cpu()
                for i in range(0, len(patches), batch)
            ])
    return out


def draw(days, count, rng):
    """Trays to weigh and trays to guess, never from the same day. Half of the days go to each."""
    names = np.unique(days)
    weighed_days = rng.permutation(names)[: max(1, len(names) // 2)]
    pool = np.flatnonzero(np.isin(days, weighed_days))
    return rng.choice(pool, min(count, len(pool)), replace=False), np.setdiff1d(
        np.arange(len(days)), pool)


def blind_estimate(model, points):
    with torch.inference_mode():
        return UNIT * model.adapt(points[:0], torch.zeros(0), points)[0].numpy()


def copies(models, kind):
    return [name for name in models if name.startswith(kind)]


def first_estimate(models, points, kind):
    """What the copies of one kind of model make of each photo with nothing weighed, averaged."""
    return np.mean([blind_estimate(models[name], points[name]) for name in copies(models, kind)],
                   axis=0)


def tuned_estimate(models, points, seen, grams, new, kind, steps, rate):
    return np.mean([fine_tuned(Tuned(models[name], points[name]), seen, grams, new, steps, rate)
                    for name in copies(models, kind)], axis=0)


def adapted(model, points, seen, grams, new, look=None):
    """`look` is what `looks` makes of all photos, for a model that also learns from own trays."""
    y = torch.as_tensor(grams / UNIT, dtype=torch.float32)
    own = () if look is None else ((look[seen], look[new]),)
    with torch.inference_mode():
        mean, spread = model.adapt(points[seen], y, points[new], *own)
    return UNIT * mean.numpy(), UNIT * spread.numpy()


def forecasts(models, kitchen, seen, new, settings):
    """Grams for each unseen tray by every method, and the spread of those that give one."""
    grams, points = kitchen.grams[seen], kitchen.points
    start, trust = settings["factor"]
    first = first_estimate(models, points, start)
    out = {
        "same guess": same_guess(grams, len(new), settings["usual"]),
        "no weighing": first[new],
        "one factor": one_factor(first[seen], grams, first[new], trust),
    }
    if len(seen) > 1:
        kind, *shape = settings["own few" if len(seen) <= FEW else "own many"]
        whole = kitchen.whole[kind]
        out["own trays only"] = alone(whole[seen], grams, whole[new], *shape)
    else:
        out["own trays only"] = out["same guess"]
    out["fine-tuned"] = tuned_estimate(models, points, seen, grams, new, *settings["tuned"])
    if kitchen.pixels is not None:
        area = kitchen.pixels
        if len(seen) and area[seen].any():
            out["outlined by hand"] = area[new] * (area[seen] @ grams) / (area[seen] @ area[seen])
        else:
            out["outlined by hand"] = out["same guess"]
    spreads = {}
    look = looks(torch.as_tensor(kitchen.whole["short"], dtype=torch.float32))
    for name, kind, own in (("both", "closed", look), ("closed", "closed", None),
                            ("reader", "reader", None)):
        parts = [adapted(models[key], points[key], seen, grams, new, own)
                 for key in copies(models, kind)]
        if parts:
            means, wide = (np.stack(part) for part in zip(*parts))
            out[name] = means.mean(axis=0)
            spreads[name] = np.sqrt((wide**2).mean(axis=0) + means.var(axis=0))
    return out, spreads


class Tuned:
    """Lets fine-tuning look descriptions up instead of reading the photos again."""

    def __init__(self, model, points):
        self.usual, self.known = model.usual, points

    def points(self, index):
        return self.known[index]
