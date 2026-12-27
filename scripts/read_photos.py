"""Turn the plain Nutrition5k photos into patch features, kept to their main 128 directions."""

import argparse
from pathlib import Path

import numpy as np

from plate_waste_estimator.data import DATA, nutrition5k
from plate_waste_estimator.features import embed, load_model

CACHE = DATA / "cache"
KEPT = 128


def directions(patches):
    """Mean and main directions of patch features, from Nutrition5k alone."""
    flat = patches.reshape(-1, patches.shape[-1]).astype(np.float64)
    mean = flat.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov(flat - mean, rowvar=False))
    print(f"{KEPT} directions keep {values[-KEPT:].sum() / values.sum():.0%} of the variation")
    return mean.astype(np.float32), vectors[:, ::-1][:, :KEPT].astype(np.float32)


def main():
    CACHE.mkdir(exist_ok=True)
    photos = [Path(path) for path in nutrition5k().photo]
    model = load_model("mps")
    pick = np.random.default_rng(0).choice(len(photos), 200, replace=False)
    mean, axes = directions(embed([photos[i] for i in pick], model, "mps"))
    np.savez(CACHE / "directions.npz", mean=mean, axes=axes)
    small = [
        ((embed(photos[start : start + 128], model, "mps") - mean) @ axes).astype(np.float16)
        for start in range(0, len(photos), 128)
    ]
    np.save(CACHE / "nutrition5k.npy", np.concatenate(small))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
