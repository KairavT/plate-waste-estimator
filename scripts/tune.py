"""Give every simple method its best settings, so that the race is fair.

They are chosen on the early canteen days, leftovers and full trays together, which are the same
photos the design of the adapting models was chosen on. The methods that start from a trained model
may start from either kind: the one that never saw a weighed tray, or the one that learned to adapt.
"""

import argparse
import json
from itertools import product

import numpy as np
import torch
from score import load_kitchen
from threadpoolctl import threadpool_limits
from train import CACHE, load_models

from plate_waste_estimator.rivals import alone, one_factor
from plate_waste_estimator.trial import FEW, draw, first_estimate, tuned_estimate

COUNTS = (1, 2, 3, 5, 8, 12, 20, 30, 50)
STARTS = ("blind", "closed")


def main(draws=16):
    torch.set_num_threads(2)
    models = {name: model for name, model in load_models().items() if name.startswith(STARTS)}
    places = [load_kitchen(name, models) for name in ("canteen-early", "canteen-early-full")]
    tries = [(place, *draw(place.days, max(COUNTS), np.random.default_rng([3, i])))
             for i in range(draws) for place in places]
    first = {(id(place), kind): first_estimate(models, place.points, kind)
             for place in places for kind in STARTS}

    def best(options, guess, counts=COUNTS):
        errors = [np.mean([np.abs(guess(place, seen[:k], new, *option) - place.grams[new]).mean()
                           for place, seen, new in tries for k in counts]) for option in options]
        print(f"{options[int(np.argmin(errors))]}: {min(errors):.1f} g off", flush=True)
        return options[int(np.argmin(errors))]

    def factor(place, seen, new, kind, trust):
        estimate = first[id(place), kind]
        return one_factor(estimate[seen], place.grams[seen], estimate[new], trust)

    def tuned(place, seen, new, *option):
        return tuned_estimate(models, place.points, seen, place.grams[seen], new, *option)

    def own(place, seen, new, kind, *shape):
        whole = place.whole[kind]
        return alone(whole[seen], place.grams[seen], whole[new], *shape)

    ways = list(product(["short", "full"], [0.01, 0.03, 0.1, 0.3, 1, 3], [None, 1, 2, 4]))
    with threadpool_limits(1):
        settings = {
            "usual": float(np.median(np.load(CACHE / "practice_grams.npy"))),
            "factor": best(list(product(STARTS, [0.02, 0.1, 0.3, 1, 3])), factor),
            "own few": best(ways, own, [k for k in COUNTS if 1 < k <= FEW]),
            "own many": best(ways, own, [k for k in COUNTS if k > FEW]),
            "tuned": best(list(product(STARTS, [20, 60], [0.01, 0.03, 0.1])), tuned, (1, 5, 20)),
        }
    (CACHE / "settings.json").write_text(json.dumps(settings))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
