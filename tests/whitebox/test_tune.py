"""The rivals get their settings from the early canteen days and from nowhere else."""

import json

import numpy as np
import torch
import tune

from plate_waste_estimator.adapt import Closed
from plate_waste_estimator.trial import Kitchen


def test_the_best_settings_on_the_early_days_are_kept(tmp_path, monkeypatch, capsys):
    torch.manual_seed(0)
    torch.set_num_threads(1)
    models = {f"{kind}-0": Closed(6, 4).eval() for kind in ("blind", "closed", "reader")}
    rng, asked = np.random.default_rng(0), []

    def place(name, chosen):
        asked.append(name)
        assert set(chosen) == {"blind-0", "closed-0"}
        whole = rng.normal(size=(24, 3))
        points = {key: torch.randn(24, 5) for key in chosen}
        grams = 100 + 30 * whole[:, 0]  # a straight line, so a straight line has to win
        return Kitchen(grams, np.repeat(np.arange(6), 4), {"short": whole, "full": whole * 0}, points)

    np.save(tmp_path / "practice_grams.npy", np.array([[10.0, 70], [90, 500]]))
    monkeypatch.setattr(tune, "CACHE", tmp_path)
    monkeypatch.setattr(tune, "load_models", lambda: models)
    monkeypatch.setattr(tune, "load_kitchen", place)
    monkeypatch.setattr(tune, "tuned_estimate", lambda *a: np.full(len(a[4]), 100.0 * a[-1]))
    tune.main(draws=2)
    assert asked == ["canteen-early", "canteen-early-full"]
    settings = json.loads((tmp_path / "settings.json").read_text())
    assert settings["usual"] == 80 and settings["own few"] == ["short", 0.01, None]
    assert settings["tuned"][2] == 0.1  # the stand-in is closest to the truth there
    assert capsys.readouterr().out.count("g off") == 4
