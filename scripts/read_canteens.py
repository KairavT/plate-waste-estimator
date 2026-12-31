"""Turn the photos of the real test kitchens into the same patch features as the practice halls."""

import argparse

import numpy as np

from plate_waste_estimator.data import DATA, flic, fpb, lefood
from plate_waste_estimator.features import embed, load_model

KEPT = 64
SETS = {"flic": flic, "lefood": lefood, "fpb": fpb}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="*", default=list(SETS))
    names = parser.parse_args().sets
    if not set(names) <= set(SETS):
        parser.error("the sets are " + ", ".join(SETS))
    model = load_model("mps")
    known = np.load(DATA / "cache" / "directions.npz")
    for name in names:
        trays = SETS[name]()
        patches = embed(list(trays.photo), model, "mps")
        small = ((patches - known["mean"]) @ known["axes"][:, :KEPT]).astype(np.float16)
        np.save(DATA / "cache" / f"{name}.npy", small)
        np.save(DATA / "cache" / f"{name}_whole.npy", patches.mean(axis=1))
        print(f"{name}: {len(trays)} photos")


if __name__ == "__main__":
    main()
