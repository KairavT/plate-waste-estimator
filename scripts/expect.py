"""Answers from Python that the website has to reproduce, for made-up models and trays."""

import argparse
import json

import numpy as np
import torch
from score import RESULTS

from plate_waste_estimator.adapt import UNIT, Closed, looks
from plate_waste_estimator.pick import light_to_heavy

FILE = RESULTS.parent / "tests" / "site" / "expected.json"


def numbers(values):
    return np.round(torch.as_tensor(values).detach().double().numpy(), 6).tolist()


def as_json(model):
    norm, first, _, second = model.describe.layers
    layer = lambda part: {"weights": numbers(part.weight), "shift": numbers(part.bias)}
    return {
        **{name: numbers(getattr(model, name)) for name in ("usual", "varies", "noise")},
        "belief": model.belief,
        "own": dict(zip(("size", "bend", "level"), model.own)),
        "describe": {"norm": {"scale": numbers(norm.weight), "shift": numbers(norm.bias)},
                     "first": layer(first), "second": layer(second)},
    }


def main():
    cases = []
    for seed in range(24):
        torch.manual_seed(seed)
        count, known = 6 + seed % 5, seed % 6
        models = [Closed(features=6, size=5).double().eval() for _ in range(1 + seed % 3)]
        for model in models:
            with torch.no_grad():  # a fresh model says about 0 g for every tray, which checks little
                model.usual.normal_(0, 2)
                model.usual[-1] = 20
                model.varies.normal_(0, 0.5)
            model.load_state_dict({k: v.round(decimals=6) for k, v in model.state_dict().items()})
        photos = (torch.randn(count, 9, 6, dtype=torch.float64) * 3 + 2).round(decimals=6)
        grams = torch.rand(known, dtype=torch.float64).mul(400).round()
        with torch.inference_mode():
            ready = photos - photos.mean((0, 1))
            points = [model.points(ready) for model in models]
            look = looks(ready.mean(1))
            pairs = [m.adapt(p[:known], grams / UNIT, p, (look[:known], look))
                     for m, p in zip(models, points)]
            means = torch.stack([mean for mean, _ in pairs])
            variance = torch.stack([s**2 for _, s in pairs]).mean(0) + means.var(0, correction=0)
            first = torch.stack([m.adapt(p[:0], grams[:0], p)[0] for m, p in zip(models, points)])
            order = light_to_heavy(first.mean(0).numpy())
        cases.append({
            "models": [as_json(m) for m in models],
            "photos": numbers(photos.flatten(1)),
            "weighed": [{"index": i, "grams": float(g)} for i, g in enumerate(grams)],
            "grams": numbers(UNIT * means.mean(0)),
            "spreads": numbers(UNIT * variance.sqrt()),
            "next": next(int(i) for i in order if i >= known),
        })
    FILE.write_text(json.dumps(cases))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
