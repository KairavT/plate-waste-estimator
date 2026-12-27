"""Read the downloaded sets into tables with one row per photo and its grams."""

import csv
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parents[2] / "data"
COURSES = ("First", "Second", "Side", "Bread")
MOST_GRAMS = 1500  # heavier Nutrition5k plates are recording errors


def nutrition5k(root=DATA / "nutrition5k"):
    """Weighed dishes. `block` is the day of the scan, because the same plate was often
    photographed again minutes later with one more thing on it."""
    rows = []
    for cafe in (1, 2):
        with open(root / f"dish_metadata_cafe{cafe}.csv", newline="") as file:
            for row in csv.reader(file):
                rows.append((row[0], f"cafe{cafe}", float(row[2]), "|".join(row[7::7])))
    table = pd.DataFrame(rows, columns=["id", "place", "grams", "foods"])
    table["photo"] = [root / "photos" / f"{dish}.jpg" for dish in table.id]
    table["block"] = pd.to_datetime(table.id.str[5:].astype(int), unit="s").dt.date.astype(str)
    there = table.photo.map(Path.exists)
    right = table.grams.between(1, MOST_GRAMS)
    return table[there & right].reset_index(drop=True)


def flic(root=DATA / "flic"):
    """Canteen trays, two rows each: `full` on the way out and `left` on the way back.

    The grams of a tray are the sum of its courses. Pixels are those of the hand-drawn masks."""
    table = pd.read_csv(root / "FLIC_grams.csv")
    table.columns = [name.replace("gull", "full") for name in table.columns]
    menu = pd.read_csv(root / "FLIC_menu.csv")
    menu.index = pd.to_datetime(menu.Date, dayfirst=True).dt.date.astype(str)
    parts = []
    for state in ("full", "left"):
        part = pd.DataFrame({"tray": table.Date.astype(str) + "_" + table.QR_code.astype(str)})
        part["state"] = state
        part["block"] = pd.to_datetime(table.Date).dt.date.astype(str)
        for course in COURSES:
            part[f"{course}_grams"] = table[f"{course}_{state}_grams"].astype(float)
            part[f"{course}_pixels"] = table[f"{course}_{state}_pixels"].astype(float)
        part["grams"] = part[[f"{course}_grams" for course in COURSES]].sum(axis=1)
        part["pixels"] = part[[f"{course}_pixels" for course in COURSES]].sum(axis=1)
        stems = table[f"Filename_{state}"].map(lambda name: Path(name).stem)
        part["photo"] = [root / f"{state}_images" / f"{stem}.jpg" for stem in stems]
        part["mask"] = [root / f"{state}_masks" / f"{stem}.png" for stem in stems]
        parts.append(part)
    trays = pd.concat(parts, ignore_index=True)
    trays["First_food"] = trays.block.map(menu.iloc[:, 2])  # its header says Italian, it is English
    trays["Second_food"] = trays.block.map(menu.iloc[:, 3])
    return trays


def early_days(trays):
    """The first half of the days. Every choice was made on these, the rest is for the score."""
    days = sorted(trays.block.unique())
    return days[: len(days) // 2]


def lefood(root=DATA / "lefood"):
    """Indonesian dishes, two rows each: `full` before eating and `left` after."""
    table = pd.read_excel(root / "data_original.xlsx")
    table.columns = [str(name).strip().lower() for name in table.columns]

    def column(*words):
        return next(name for name in table.columns if all(word in name for word in words))

    parts = []
    for state, word in (("full", "before"), ("left", "after")):
        photos = table[column("image", word)].astype(str).str.strip()
        part = pd.DataFrame({"tray": np.arange(len(table)), "state": state})
        part["block"] = table[column("id")].astype(str)
        part["food"] = table[column("name")].astype(str).str.strip()
        part["grams"] = pd.to_numeric(table[column("weight", word)], errors="coerce")
        part["photo"] = [root / "photos" / name for name in photos]
        parts.append(part)
    trays = pd.concat(parts, ignore_index=True)
    return trays[trays.grams.notna() & trays.photo.map(Path.exists)].reset_index(drop=True)
