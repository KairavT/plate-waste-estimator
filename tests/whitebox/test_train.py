"""The practice halls that the training is given."""

import numpy as np
import pandas as pd
import torch
import train


def test_real_plates_come_with_their_own_grams(tmp_path, monkeypatch):
    """Every patch of a plate here is as large as the plate is heavy, so a mix-up would show."""
    grams = np.arange(1, 61) * 5.0
    made = np.random.default_rng(0).normal(size=(3, 8, 768, 4)).astype(np.float16)
    np.save(tmp_path / "practice.npy", made)
    np.save(tmp_path / "practice_grams.npy", np.full((3, 8), 7.0))
    np.save(tmp_path / "nutrition5k.npy", np.broadcast_to(grams[:, None, None], (60, 768, 6)).astype(np.float16))
    np.savez(tmp_path / "plates.npz", kinds=np.arange(60) % 5, later=np.arange(60) >= 40)
    monkeypatch.setattr(train, "CACHE", tmp_path)
    monkeypatch.setattr(train, "nutrition5k", lambda: pd.DataFrame({"grams": grams}))
    patches, weights = train.load_practice(real=6)
    assert patches.shape == (9, 8, 192, 4) and weights.shape == (9, 8)
    assert (weights[:3] == 7).all() and weights[3:].max() <= grams[39]
    assert torch.allclose(patches[3:].float().mean((2, 3)), weights[3:])
