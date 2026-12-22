"""Photograph the made-up dining halls and turn the photos into patch features.

Practice halls use the plates of the first 80% of Nutrition5k, trial halls the later days, so a
trial hall never serves food that was practised on.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from PIL import Image
from sklearn.cluster import KMeans

from plate_waste_estimator.data import DATA, nutrition5k
from plate_waste_estimator.density import fit, grams_map, later_days
from plate_waste_estimator.features import embed, load_model
from plate_waste_estimator.features import fit as frame
from plate_waste_estimator.kitchens import lift, make_tray, new_look, patch_grid

CACHE = DATA / "cache"
DAYS, TRAYS = 4, 10  # in each hall
FOODS = 40
KEPT = 64


def plates():
    """Every Nutrition5k plate with its grams map, its kind of food, and whether it is held out."""
    table = nutrition5k()
    patches = np.load(CACHE / "nutrition5k.npy", mmap_mode="r")
    later = later_days(table.block.to_numpy())
    model = fit(patches[~later], table.grams.to_numpy()[~later], device="mps")
    weights = grams_map(model, patches)
    torch.save(model.state_dict(), CACHE / "grams_map.pt")
    guess = weights.sum(axis=1)
    error = np.abs(guess - table.grams)[later].mean()
    plain = np.abs(table.grams[later] - table.grams[~later].median()).mean()
    print(f"grams map on later days: off by {error:.0f} g, one guess for all {plain:.0f} g", flush=True)
    share = weights / guess[:, None]
    look = np.einsum("np,npd->nd", share, np.asarray(patches, np.float32))
    kinds = KMeans(FOODS, n_init=2, random_state=0).fit(look[~later]).predict(look)
    return table, weights, kinds, later


def hall(job):
    seed, photos, weights, grams, kinds = job
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    look = new_look(rng)
    here = np.unique(kinds)
    menu = rng.choice(here, min(len(here), 10), replace=False)
    heavy = {int(kind): float(np.exp(rng.normal(0, 0.2))) for kind in here}
    whole = float(np.exp(rng.normal(0, 0.2)))
    clean = rng.uniform(0.3, 1.2)  # how much people here tend to finish
    out, total = [], []
    for _ in range(DAYS):
        today = rng.choice(menu, min(len(menu), 4), replace=False)
        fits = np.flatnonzero(np.isin(kinds, today))
        for _ in range(TRAYS):
            count = rng.integers(look.plates[0], look.plates[1] + 1)
            chosen = rng.choice(fits, count)
            dishes = []
            for i in chosen:
                with Image.open(photos[i]) as opened:
                    photo = frame(opened)
                actual = grams[i] * whole * heavy[int(kinds[i])]
                dishes.append(lift(photo, patch_grid(weights[i]), actual))
            remaining = np.where(rng.random(count) < 0.15, 1.0, rng.beta(clean, 1.3, count))
            photo, left = make_tray(rng, look, dishes, np.clip(remaining, 0.01, 1))
            out.append(np.asarray(photo))
            total.append(left)
    return np.stack(out), np.array(total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--practice", type=int, default=200)
    parser.add_argument("--trial", type=int, default=40)
    options = parser.parse_args()
    table, weights, kinds, later = plates()
    np.savez(CACHE / "plates.npz", weights=weights, kinds=kinds, later=later)
    known = np.load(CACHE / "directions.npz")
    mean, axes = known["mean"], known["axes"][:, :KEPT]
    model = load_model("mps")
    photos, grams = [str(p) for p in table.photo], table.grams.to_numpy()
    rng = np.random.default_rng(1)
    for name, count, allowed in (("practice", options.practice, ~later), ("trial", options.trial, later)):
        jobs = []
        for number in range(count):
            some = rng.choice(np.flatnonzero(allowed), min(500, allowed.sum()), replace=False)
            seed = (0 if name == "practice" else 1_000_000) + number
            jobs.append((seed, [photos[i] for i in some], weights[some], grams[some], kinds[some]))
        file = np.lib.format.open_memmap(CACHE / f"{name}.npy", "w+", np.float16,
                                         (count, DAYS * TRAYS, 768, KEPT))
        totals = np.zeros((count, DAYS * TRAYS))
        with ProcessPoolExecutor(2) as pool:
            for number, (images, total) in enumerate(pool.map(hall, jobs)):
                frames = [Image.fromarray(image) for image in images]
                file[number] = (embed(frames, model, "mps", batch=24) - mean) @ axes
                totals[number] = total
                if number % 40 == 39:
                    print(f"{name}: {number + 1} of {count} halls", flush=True)
        np.save(CACHE / f"{name}_grams.npy", totals)


if __name__ == "__main__":
    main()
