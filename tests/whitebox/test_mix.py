"""The choice of how much a kitchen's own trays add."""

import numpy as np
import pandas as pd
import pytest
import torch
from mix import ALONE, compare, errors

from plate_waste_estimator.adapt import Closed, looks
from plate_waste_estimator.trial import Kitchen, adapted, describe, draw


def table(few, many):
    rows = [(option, k, {ALONE: 100.0, "new": few if k == 5 else many}[option], share)
            for option, share in ((ALONE, 0.8), ("new", 0.9)) for k in (5, 20)]
    return pd.DataFrame(rows, columns=["option", "weighed", "error", "inside"]).set_index(
        ["option", "weighed"])


def test_kitchens_count_the_same_however_heavy_their_trays_are():
    found = compare([table(50, 80), table(200, 80)])
    assert found.loc[ALONE, ["few", "many"]].tolist() == [1, 1]
    assert found.loc["new", ["few", "many"]].tolist() == pytest.approx([1.0, 0.8])
    assert found.loc["new", "inside from"] == found.loc["new", "to"] == 0.9


def test_errors_are_those_of_the_models_in_the_race():
    torch.manual_seed(0)
    models = {f"closed-{i}": Closed(6, 4).eval() for i in range(2)}
    patches = np.random.default_rng(1).normal(size=(24, 5, 6)).astype(np.float32)
    kitchen = Kitchen(np.linspace(20, 300, 24), np.repeat(np.arange(4), 6),
                      {"short": patches.mean(1)}, describe(models, patches))
    found = errors(kitchen, models, 1, {ALONE: None, "strong": (3.0, 2.0, 2.0)})
    seen, new = draw(kitchen.days, 50, np.random.default_rng([5, 0]))
    seen, look = seen[:5], looks(torch.as_tensor(kitchen.whole["short"]))
    for option, own in ((ALONE, None), ("strong", look)):
        for model in models.values():
            model.own = (3.0, 2.0, 2.0)
        guess = np.mean([adapted(m, kitchen.points[n], seen, kitchen.grams[seen], new, own)[0]
                         for n, m in models.items()], axis=0)
        assert found.error[option, 5] == pytest.approx(np.abs(guess - kitchen.grams[new]).mean())
