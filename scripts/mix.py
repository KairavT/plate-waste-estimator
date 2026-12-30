"""How much should a kitchen's own trays add to what the practised model expects?

Tried on kitchens that take no part in the final score: the early canteen days, leftovers and full
trays, the later days of Nutrition5k as if they were one kitchen, and the made-up trial halls.
"""

import argparse
from itertools import product

import numpy as np
import pandas as pd
import torch
from score import REACH, load_halls, load_kitchen
from train import CACHE, load_models

from plate_waste_estimator.adapt import Closed, looks
from plate_waste_estimator.data import nutrition5k
from plate_waste_estimator.density import later_days
from plate_waste_estimator.trial import Kitchen, adapted, describe, draw, prepare

COUNTS = (1, 2, 3, 5, 8, 12, 20, 50)
FEW = 8
ALONE = "practice only"
OPTIONS = {ALONE: None} | {f"{own:4.1f} {bend:4.0f} {level:5.0f}": (own, bend, level) for own, bend, level
                           in product((0.5, 1.0, 2.0), (2.0, 4.0, 8.0), (1.0, 2.0))}


def plates(models):
    """Single plates from the days of Nutrition5k that the practice halls serve no food from."""
    table = nutrition5k()
    rows = np.flatnonzero(later_days(table.block.to_numpy()))
    patches = np.load(CACHE / "nutrition5k.npy", mmap_mode="r")[rows]
    ready = prepare(patches[..., : np.load(CACHE / "trial.npy", mmap_mode="r").shape[-1]])
    whole = ready.mean(1).numpy()
    return Kitchen(table.grams.to_numpy()[rows], table.block.to_numpy()[rows],
                   {"short": whole, "full": whole}, describe(models, ready))


def errors(kitchen, models, draws, options=OPTIONS):
    """Grams off, and how often the 80% range held, for each option and number of weighed trays."""
    look = looks(torch.as_tensor(kitchen.whole["short"], dtype=torch.float32))
    rows = []
    for number in range(draws):
        order, new = draw(kitchen.days, max(COUNTS), np.random.default_rng([5, number]))
        for (label, option), k in product(options.items(), COUNTS):
            if k > len(order):
                continue
            seen, means, variances = order[:k], [], []
            for name, model in models.items():
                model.own = option or Closed.own
                mean, spread = adapted(model, kitchen.points[name], seen, kitchen.grams[seen], new,
                                       look if option else None)
                means.append(mean)
                variances.append(spread**2)
            off = np.abs(np.mean(means, axis=0) - kitchen.grams[new])
            wide = np.sqrt(np.mean(variances, axis=0) + np.var(means, axis=0))
            rows.append((label, k, off.mean(), (off <= REACH * wide).mean()))
    table = pd.DataFrame(rows, columns=["option", "weighed", "error", "inside"])
    return table.groupby(["option", "weighed"], sort=False).mean()


def compare(tables):
    """Error as a share of the practised model alone, averaged over the kitchens so that each counts
    the same, for few and for many weighed trays. And the lowest and highest share inside the range."""
    out = {}
    for option in tables[0].index.unique("option"):
        ratios = [np.log(table.error[option] / table.error[ALONE]) for table in tables]
        inside = [table.inside[option].mean() for table in tables]
        out[option] = {"few": np.exp(np.mean([r[r.index <= FEW].mean() for r in ratios])),
                       "many": np.exp(np.mean([r[r.index > FEW].mean() for r in ratios])),
                       "inside from": min(inside), "to": max(inside)}
    return pd.DataFrame(out).T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=16)
    draws = parser.parse_args().draws
    torch.set_num_threads(1)
    models = {name: model for name, model in load_models().items() if name.startswith("closed")}
    tables = [errors(load_kitchen(name, models), models, draws)
              for name in ("canteen-early", "canteen-early-full")]
    tables.append(errors(plates(models), models, draws))
    halls = [errors(hall, models, 1) for hall in load_halls(models)]
    tables.append(pd.concat(halls).groupby(level=[0, 1], sort=False).mean())
    print(" own bend level   few  many   80% range held")
    for option, row in compare(tables).iterrows():
        print(f"{option:15s}{row.few:6.1%}{row.many:7.1%}   {row['inside from']:.0%} to {row['to']:.0%}")


if __name__ == "__main__":
    main()
