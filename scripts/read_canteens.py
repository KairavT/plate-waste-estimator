"""Turn the photos of the real test kitchens into the same patch features as the practice halls."""

import argparse

import numpy as np

from plate_waste_estimator.data import DATA, flic, lefood
from plate_waste_estimator.features import embed, load_model

KEPT = 64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="*", default=["flic", "lefood"])
    model = load_model("mps")
    known = np.load(DATA / "cache" / "directions.npz")
    for name in parser.parse_args().sets:
        trays = {"flic": flic, "lefood": lefood}[name]()
        patches = embed(list(trays.photo), model, "mps")
        small = ((patches - known["mean"]) @ known["axes"][:, :KEPT]).astype(np.float16)
        np.save(DATA / "cache" / f"{name}.npy", small)
        np.save(DATA / "cache" / f"{name}_whole.npy", patches.mean(axis=1))
        print(f"{name}: {len(trays)} photos")


if __name__ == "__main__":
    main()
