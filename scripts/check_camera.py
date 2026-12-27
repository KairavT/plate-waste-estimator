"""The first question: can a photo of a returned tray beat guessing at all?

Every tray is forecast from trays of other days. No other kitchens are used yet, and only the
first half of the days is looked at: the second half is kept for the final score.
"""

import argparse

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from plate_waste_estimator.data import early_days, flic
from plate_waste_estimator.features import embed, load_model


def forecasts(x, y, days):
    guess = {name: np.zeros(len(y)) for name in ("same guess for all", "camera", "pixels")}
    for train, test in GroupKFold(11).split(x["photo"], groups=days):
        guess["same guess for all"][test] = np.median(y[train])
        model = make_pipeline(StandardScaler(), RidgeCV(np.logspace(1, 6, 21)))
        guess["camera"][test] = model.fit(x["photo"][train], y[train]).predict(x["photo"][test])
        area = x["pixels"]
        guess["pixels"][test] = area[test] * (area[train] @ y[train]) / (area[train] @ area[train])
    return {name: np.clip(value, 0, None) for name, value in guess.items()}


def main():
    trays = flic()
    trays = trays[(trays.state == "left") & trays.block.isin(early_days(trays))]
    patches = embed(list(trays.photo), load_model("mps"), "mps")
    x = {"photo": patches.mean(axis=1), "pixels": trays.pixels.to_numpy()}
    y, days = trays.grams.to_numpy(), trays.block.to_numpy()
    print(f"{len(y)} returned trays, {y.mean():.0f} g left on average, median {np.median(y):.0f} g")
    with threadpool_limits(2):
        found = forecasts(x, y, days)
    base = np.abs(found["same guess for all"] - y)
    rng = np.random.default_rng(0)
    names = np.unique(days)
    draws = [np.concatenate([np.flatnonzero(days == d) for d in rng.choice(names, len(names))])
             for _ in range(2000)]
    for name, value in found.items():
        error = np.abs(value - y)
        low, high = np.percentile([1 - error[d].mean() / base[d].mean() for d in draws], [2.5, 97.5])
        totals = [abs(value[days == d].sum() / y[days == d].sum() - 1) for d in names]
        print(f"{name:20s} off by {error.mean():5.1f} g per tray, {1 - error.mean() / base.mean():5.0%} "
              f"better than guessing ({low:.0%} to {high:.0%}), daily total off by {np.mean(totals):.0%}")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
