"""The picture of made-up halls in the README: one row per hall."""

import argparse

import numpy as np
from make_kitchens import CACHE, hall
from PIL import Image, ImageDraw, ImageFont
from score import RESULTS

from plate_waste_estimator.data import nutrition5k

FIGURES = RESULTS.parent / "figures"
SIZE, GAP, SHOWN = (320, 240), 8, 4


def main(seeds=(0, 2, 4)):
    table, plates = nutrition5k(), np.load(CACHE / "plates.npz")
    allowed = np.flatnonzero(~plates["later"])
    some = np.random.default_rng(3).choice(allowed, 500, replace=False)
    photos = [str(table.photo.iloc[i]) for i in some]
    grams = table.grams.to_numpy()[some]
    wide, high = (SHOWN * (SIZE[0] + GAP) - GAP, len(seeds) * (SIZE[1] + GAP) - GAP)
    sheet = Image.new("RGB", (wide, high), "white")
    font = ImageFont.load_default(18)
    for row, seed in enumerate(seeds):
        images, totals = hall((seed, photos, plates["weights"][some], grams, plates["kinds"][some]))
        for column in range(SHOWN):
            tray = column * 10  # one from each day
            tile = Image.fromarray(images[tray]).resize(SIZE)
            pen, label = ImageDraw.Draw(tile), f"{totals[tray]:.0f} g"
            pen.rectangle((0, 0, 12 + pen.textlength(label, font), 26), fill="white")
            pen.text((6, 2), label, fill="#17241d", font=font)
            sheet.paste(tile, (column * (SIZE[0] + GAP), row * (SIZE[1] + GAP)))
    FIGURES.mkdir(exist_ok=True)
    sheet.save(FIGURES / "made-up-halls.jpg", quality=85)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
