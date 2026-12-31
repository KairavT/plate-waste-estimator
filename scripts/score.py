"""Score every method in kitchens it has not seen.

trial          40 made-up halls that were not practised on
canteen-early  the first 11 days of the Italian canteen, used while building
canteen-late   its last 11 days, looked at once everything was settled
lefood         the Indonesian dishes, also only at the end
fpb-full       set meals from a lab in Kazakhstan, downloaded after the model was finished

With -full after the name of a real kitchen, the same trays before anyone ate from them.
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from train import CACHE, DAYS, load_models

from plate_waste_estimator.data import early_days, flic, fpb, lefood
from plate_waste_estimator.trial import Kitchen, describe, draw, forecasts, prepare

TRIED = (0, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80)
KITCHENS = ["trial"] + [name + state for name in ("canteen-early", "canteen-late", "lefood")
                       for state in ("", "-full")] + ["fpb-full"]
RESULTS = CACHE.parent.parent / "results"
REACH = 1.2816  # 8 times in 10 a bell curve stays this many spreads from its middle


def load_kitchen(name, models):
    state = "full" if name.endswith("-full") else "left"
    name = name.removesuffix("-full")
    source = "flic" if name.startswith("canteen") else name
    trays = {"flic": flic, "lefood": lefood, "fpb": fpb}[source]()
    use = (trays.state == state).to_numpy()
    if name.startswith("canteen"):
        early = trays.block.isin(early_days(trays)).to_numpy()
        use = use & (early if name.endswith("early") else ~early)
    ready = prepare(np.load(CACHE / f"{source}.npy", mmap_mode="r")[np.flatnonzero(use)])
    here = trays[use]
    whole = {"short": ready.mean(1).numpy(), "full": np.load(CACHE / f"{source}_whole.npy")[use]}
    return Kitchen(here.grams.to_numpy(), here.block.to_numpy(), whole, describe(models, ready),
                   here.pixels.to_numpy() if "pixels" in here else None)


def load_halls(models):
    patches = np.load(CACHE / "trial.npy", mmap_mode="r")
    grams = np.load(CACHE / "trial_grams.npy")
    days = np.repeat(np.arange(DAYS), patches.shape[1] // DAYS)
    for one, y in zip(patches, grams):
        ready = prepare(one)
        whole = ready.mean(1).numpy()  # the full description was not kept for made-up halls
        yield Kitchen(y, days, {"short": whole, "full": whole}, describe(models, ready))


class Tally:
    """Adds up how well each method does on each day, over all tries in which that day was guessed.

    `error` is grams off per tray, `total` the share the day's sum is off, `inside` how often the 80%
    range held the truth and `width` how wide it was."""

    def __init__(self, days):
        self.names, self.day = np.unique(days, return_inverse=True)
        self.sums = {}

    def add(self, key, new, guess, actual, spread=None):
        day, count = self.day[new], len(self.names)
        per_day = lambda values: np.bincount(day, values, count)
        trays, off = per_day(np.ones(len(new))), np.abs(guess - actual)
        parts = {"error": per_day(off), "total": trays * np.abs(
            per_day(guess) / np.maximum(per_day(actual), 1) - (per_day(actual) > 0))}
        if spread is not None:
            parts["inside"] = per_day(off <= REACH * spread)
            parts["width"] = per_day(2 * REACH * spread)
        kept = self.sums.setdefault(key, {"trays": 0, "tries": 0})
        kept["trays"] = kept["trays"] + trays
        kept["tries"] = kept["tries"] + (trays > 0)
        for name, values in parts.items():
            kept[name] = kept.get(name, 0) + values

    def table(self):
        """One row per day, number of weighed trays and method, averaged over the tries."""
        parts = []
        for (weighed, method), kept in self.sums.items():
            tried = kept["tries"] > 0
            row = {"weighed": weighed, "method": method, "day": self.names[tried],
                   "trays": kept["trays"][tried] / kept["tries"][tried]}
            for name in ("error", "total", "inside", "width"):
                if name in kept:
                    row[name] = kept[name][tried] / kept["trays"][tried]
            parts.append(pd.DataFrame(row))
        return pd.concat(parts, ignore_index=True)


def score(kitchen, models, settings, draws, tried=TRIED, seed=0):
    """One row per day, number of weighed trays and method."""
    tally = Tally(kitchen.days)
    most = min(len(kitchen.grams) // 2, max(tried))
    for number in range(draws):
        rng = np.random.default_rng([seed, number])
        order, new = draw(kitchen.days, most, rng)  # the first k of the same trays, for a fair race
        for k in tried:
            if k > len(order):
                continue
            means, spreads = forecasts(models, kitchen, order[:k], new, settings)
            for name, guess in means.items():
                tally.add((k, name), new, guess, kitchen.grams[new], spreads.get(name))
    return tally.table()


def curves(table, value="error"):
    """The average over all trays: a row per number of weighed trays, a column per method."""
    part = table.dropna(subset=[value])
    part = part.assign(sum=part[value] * part.trays)
    grid = part.groupby(["weighed", "method"], sort=False)[["sum", "trays"]].sum()
    return (grid["sum"] / grid.trays).unstack("method")[list(part.method.unique())]


def show(table, value="error", form="{:7.1f}"):
    grid = curves(table, value)
    print(f"{value:18s}" + "".join(f"{k:>7d}" for k in grid.index))
    for name in grid:
        print(f"{name:18s}" + "".join(form.format(v) for v in grid[name]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kitchens", nargs="+", choices=KITCHENS)
    parser.add_argument("--draws", type=int, default=200)
    options = parser.parse_args()
    torch.set_num_threads(2)
    models = load_models()
    settings = json.loads((CACHE / "settings.json").read_text())
    RESULTS.mkdir(exist_ok=True)
    with threadpool_limits(2):
        for name in options.kitchens:
            kitchens = load_halls(models) if name == "trial" else [load_kitchen(name, models)]
            draws = 5 if name == "trial" else options.draws
            table = pd.concat([score(one, models, settings, draws).assign(kitchen=number)
                               for number, one in enumerate(kitchens)])
            print(f"\n{name}")
            table.to_csv(RESULTS / f"{name}.csv.gz", index=False, float_format="%.4f")
            show(table)
            show(table, "total", "{:7.0%}")
            show(table, "inside", "{:7.0%}")
            show(table, "width", "{:7.0f}")


if __name__ == "__main__":
    main()
