"""Practise on the made-up halls and on halls of real plates: three copies of every learned method, in
about 10 minutes."""

import argparse
import time

import numpy as np
import torch

from plate_waste_estimator.adapt import Closed, Reader
from plate_waste_estimator.data import DATA, nutrition5k
from plate_waste_estimator.features import halve
from plate_waste_estimator.learn import plate_halls, practise

CACHE = DATA / "cache"
DAYS = 4
REAL = 100  # halls of real plates, next to 200 made-up ones
ALL = [f"{kind}-{seed}" for seed in range(3) for kind in ("blind", "closed", "reader")]


def build(name):
    return Reader() if name.startswith("reader") else Closed()


def load_models(names=None):
    models = {}
    for path in sorted((CACHE / "models").glob("*.pt")):
        if names is None or path.stem in names:
            models[path.stem] = build(path.stem)
            models[path.stem].load_state_dict(torch.load(path, map_location="cpu"))
            models[path.stem].eval()
    return models


def load_practice(real=REAL):
    """Patches and grams of all practice halls, the made-up ones first."""
    stored = np.load(CACHE / "practice.npy", mmap_mode="r")
    made = np.load(CACHE / "practice_grams.npy")
    known = np.load(CACHE / "plates.npz")
    rows = plate_halls(known["kinds"], ~known["later"], real, DAYS, made.shape[1] // DAYS,
                       np.random.default_rng(4))
    plates = np.load(CACHE / "nutrition5k.npy", mmap_mode="r")
    halls = [*stored, *(plates[hall][..., : stored.shape[-1]] for hall in rows)]
    patches = torch.stack([halve(torch.from_numpy(np.array(hall)).float()).half() for hall in halls])
    grams = np.concatenate([made, nutrition5k().grams.to_numpy()[rows]])
    return patches, torch.as_tensor(grams, dtype=torch.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", default=ALL)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--rest", type=float, default=0.5)
    options = parser.parse_args()
    if not set(options.names) <= set(ALL):
        parser.error("the models are " + ", ".join(ALL))
    torch.set_num_threads(2)
    (CACHE / "models").mkdir(exist_ok=True)
    patches, grams = load_practice()
    for name in options.names:
        began = time.time()
        seed = int(name.split("-")[1])
        torch.manual_seed(seed)
        model = practise(build(name), patches, grams, DAYS, options.steps, seed=seed,
                         device=options.device, blind=name.startswith("blind"), rest=options.rest,
                         note=lambda step, loss: print(f"  {step}: {loss:.3f}", flush=True))
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, CACHE / "models" / f"{name}.pt")
        print(f"{name}: {time.time() - began:.0f} s", flush=True)


if __name__ == "__main__":
    main()
