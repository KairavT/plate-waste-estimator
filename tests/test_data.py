"""Reading the sets, on tiny copies with the same layout and quirks as the real files."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from plate_waste_estimator.data import early_days, flic, lefood, nutrition5k
from plate_waste_estimator.density import later_days


def photo(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6)).save(path)


def test_nutrition5k_skips_missing_photos_and_impossible_weights(tmp_path):
    rows = ["dish_1550000000,10,120.5,1,2,3,ingr_1,rice,100,1,1,1,1,ingr_2,peas,20.5,1,1,1,1",
            "dish_1550000060,10,9000,1,2,3,ingr_1,rice,9000,1,1,1,1",
            "dish_1550090000,10,80,1,2,3,ingr_1,beans,80,1,1,1,1",
            "dish_1550180000,10,70,1,2,3,ingr_1,corn,70,1,1,1,1"]
    (tmp_path / "dish_metadata_cafe1.csv").write_text("\n".join(rows[:3]))
    (tmp_path / "dish_metadata_cafe2.csv").write_text(rows[3])
    for dish in (1550000000, 1550000060, 1550180000):
        photo(tmp_path / "photos" / f"dish_{dish}.jpg")
    table = nutrition5k(tmp_path)
    assert table.grams.tolist() == [120.5, 70] and table.foods.tolist() == ["rice|peas", "corn"]
    assert table.place.tolist() == ["cafe1", "cafe2"] and table.block.nunique() == 2


@pytest.fixture
def canteen(tmp_path):
    days = ["2024-06-27", "2024-06-27", "2024-06-28"]
    table = pd.DataFrame({
        "Filename_full": [f"{d}_120{i}_pre.png" for i, d in enumerate(days)],
        "Filename_left": [f"{d}_120{i}_post.png" for i, d in enumerate(days)],
        "Date": days, "QR_code": [1200, 1201, 1202]})
    for state, base in (("full", 100), ("left", 1)):
        for unit, times in (("grams", 1), ("pixels", 50)):
            for c, course in enumerate(("First", "Second", "Side", "Bread")):
                name = "gull" if (course, state) == ("Second", "full") else state  # as published
                table[f"{course}_{name}_{unit}"] = [times * (base + c + row) for row in range(3)]
    table.to_csv(tmp_path / "FLIC_grams.csv", index=False)
    (tmp_path / "FLIC_menu.csv").write_text(
        "Date,Weekday,First_ita,Second_eng,First_ita,Second_ita\n"
        "27-06-2024,Thursday,Pasta,Omelet,Pasta,Frittata\n28-06-2024,Friday,Rice,Ham,Riso,Prosciutto\n")
    return tmp_path


def test_canteen_pairs_each_photo_with_its_own_grams(canteen):
    trays = flic(canteen)
    full, left = trays[trays.state == "full"], trays[trays.state == "left"]
    assert full.grams.tolist() == [406, 410, 414] and left.grams.tolist() == [10, 14, 18]
    assert left.pixels.tolist() == [500, 700, 900]
    assert all("full_images" in str(p) and p.stem.endswith("_pre") for p in full.photo)
    assert all("left_images" in str(p) and p.stem.endswith("_post") for p in left.photo)
    assert left.First_food.tolist() == ["Pasta", "Pasta", "Rice"]
    assert left.Second_food.tolist() == ["Omelet", "Omelet", "Ham"]
    assert (full.tray.to_numpy() == left.tray.to_numpy()).all()


def test_early_days_are_the_first_half():
    trays = pd.DataFrame({"block": ["d3", "d1", "d2", "d5", "d4", "d1"]})
    assert early_days(trays) == ["d1", "d2"]


def test_lefood_reads_both_photos(tmp_path):
    pd.DataFrame({
        "ID": [0, 1], "Name of the food": ["rice ", "soup"],
        "Image Before Eaten": ["a_bef.JPG", "b_bef.JPG"], "Weight Before Eaten (g)": [200, 150],
        "Image After Eaten": ["a_aft.JPG", "b_aft.JPG"], "Weight after Eaten (g)": [20, None],
    }).to_excel(tmp_path / "data_original.xlsx", index=False)
    for name in ("a_bef", "b_bef", "a_aft", "b_aft"):
        photo(tmp_path / "photos" / f"{name}.JPG")
    trays = lefood(tmp_path)
    found = {(row.food, row.state): (row.grams, row.photo.name) for row in trays.itertuples()}
    assert found == {("rice", "full"): (200, "a_bef.JPG"), ("soup", "full"): (150, "b_bef.JPG"),
                     ("rice", "left"): (20, "a_aft.JPG")}


def test_held_out_days_come_last_and_are_never_split():
    blocks = np.array(["a"] * 5 + ["b"] * 3 + ["c"] * 2 + ["a"])
    later = later_days(blocks, share=0.3)
    assert set(blocks[later]) & set(blocks[~later]) == set()
    assert later.sum() >= 0.3 * len(blocks) - 1 and "a" not in blocks[later]
