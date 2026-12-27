"""Does choosing which trays to weigh beat weighing whichever comes first?

Every way of choosing gets the same photos and the same days. The chooser sees only photos from the
days when trays are weighed, never the trays it is scored on.
"""

import argparse

import numpy as np
import pandas as pd
import torch
from score import KITCHENS, RESULTS, Tally, load_halls, load_kitchen, show
from threadpoolctl import threadpool_limits
from train import load_models

from plate_waste_estimator.adapt import UNIT
from plate_waste_estimator.pick import light_to_heavy, next_tray
from plate_waste_estimator.trial import adapted, draw, first_estimate

MOST = 20
WAYS = ("as they come", "fullest first", "light to heavy", "most telling")


def order_of_weighing(way, models, points, grams, pool, guess, rng):
    pool = rng.permutation(pool)
    if way == "as they come":
        return pool[:MOST]
    if way == "fullest first":
        return pool[np.argsort(-guess[pool], kind="stable")][:MOST]
    if way == "light to heavy":
        return pool[light_to_heavy(guess[pool])][:MOST]
    can = torch.as_tensor(pool)
    weighed = torch.zeros(0, dtype=torch.long)
    known = torch.zeros(0)
    for _ in range(min(MOST, len(pool))):
        chosen = next_tray(models, points, weighed, known, can, can)
        weighed = torch.cat([weighed, torch.tensor([chosen])])
        known = torch.cat([known, torch.tensor([grams[chosen] / UNIT], dtype=torch.float32)])
    return weighed.numpy()


def race(kitchen, models, draws):
    tally = Tally(kitchen.days)
    points = [kitchen.points[key] for key in models]
    guess = first_estimate(models, kitchen.points, "closed")
    for number in range(draws):
        rng = np.random.default_rng([7, number])
        _, new = draw(kitchen.days, 1, rng)
        pool = np.setdiff1d(np.arange(len(kitchen.grams)), new)
        for way in WAYS:
            order = order_of_weighing(way, list(models.values()), points, kitchen.grams, pool, guess,
                                      rng)
            for k in (1, 2, 3, 5, 8, 12, 20):
                first = order[:k]
                mean = np.mean([adapted(model, one, first, kitchen.grams[first], new)[0]
                                for model, one in zip(models.values(), points)], axis=0)
                tally.add((k, way), new, mean, kitchen.grams[new])
    return tally.table()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kitchens", nargs="+", choices=KITCHENS)
    parser.add_argument("--draws", type=int, default=100)
    options = parser.parse_args()
    torch.set_num_threads(2)
    models = {name: model for name, model in load_models().items() if name.startswith("closed")}
    with threadpool_limits(2):
        for name in options.kitchens:
            if name == "trial":
                tables = [race(hall, models, 3) for hall in load_halls(models)]
                table = pd.concat(tables, ignore_index=True)
            else:
                table = race(load_kitchen(name, models), models, options.draws)
            table.to_csv(RESULTS / f"{name}-picking.csv.gz", index=False, float_format="%.4f")
            print(f"\n{name}")
            show(table)


if __name__ == "__main__":
    main()
