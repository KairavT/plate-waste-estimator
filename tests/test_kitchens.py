"""The made-up dining halls: the grams have to be right, or the models practise on nonsense."""

import numpy as np
import pytest
from PIL import Image

from plate_waste_estimator.features import GRID, HEIGHT, WIDTH, fit
from plate_waste_estimator.kitchens import lift, make_tray, new_look, places, serve


@pytest.fixture
def dish():
    photo = Image.new("RGB", (WIDTH, HEIGHT), (230, 230, 225))
    photo.paste((180, 40, 30), (168, 112, 280, 224))
    weights = np.zeros(GRID)
    weights[8:16, 12:20] = 2.0
    return lift(photo, weights, 128.0)


def test_lifting_keeps_the_grams_and_finds_the_plate(dish):
    assert dish.grams == 128 and dish.share.sum() == pytest.approx(1)
    assert np.allclose(dish.plate, (230, 230, 225), atol=6)
    red = dish.pixels[dish.share > 0][:, :3].mean(axis=0)
    assert red[0] > 150 and red[2] < 90


@pytest.mark.parametrize("remaining", [0.05, 0.3, 0.7, 1.0])
def test_eating_leaves_the_right_grams_and_that_much_food(dish, remaining):
    rng = np.random.default_rng(0)
    plate, grams = serve(rng, dish, remaining)
    assert grams == pytest.approx(128 * remaining, abs=2)
    pixels = np.asarray(plate, float)
    red = ((pixels[..., 0] - pixels[..., 2]) > 110) & (pixels[..., 3] > 0)
    whole = np.asarray(serve(np.random.default_rng(0), dish, 1.0)[0], float)
    full = ((whole[..., 0] - whole[..., 2]) > 110) & (whole[..., 3] > 0)
    assert red.sum() / full.sum() == pytest.approx(remaining, abs=0.12)


def test_a_tray_weighs_the_sum_of_its_plates(dish):
    rng = np.random.default_rng(4)
    photo, grams = make_tray(rng, new_look(rng), [dish, dish], [1.0, 1.0])
    assert grams == pytest.approx(256) and photo.size == (WIDTH, HEIGHT)


def test_the_same_seed_gives_the_same_photo(dish):
    def once():
        rng = np.random.default_rng(9)
        return np.asarray(make_tray(rng, new_look(rng), [dish], [0.5])[0])

    assert (once() == once()).all()


def test_plates_stay_in_the_photo():
    rng = np.random.default_rng(0)
    for _ in range(50):
        sizes = list(rng.uniform(60, 300, rng.integers(1, 5)))
        for size, (x, y) in zip(sizes, places(rng, sizes)):
            assert size / 2 - 1 <= x <= WIDTH - size / 2 + 1
            assert size / 2 - 1 <= y <= HEIGHT - size / 2 + 1


@pytest.mark.parametrize("size", [(640, 480), (480, 640), (1000, 300), (50, 50)])
def test_any_photo_fits_the_frame_whole(size):
    photo = Image.new("RGB", size, (200, 0, 0))
    framed = np.asarray(fit(photo), float)
    assert framed.shape == (HEIGHT, WIDTH, 3)
    red = (framed[..., 0] > 190) & (framed[..., 1] < 30)
    long, short = max(size), min(size)
    scale = min(WIDTH / long, HEIGHT / short)
    assert red.sum() == pytest.approx(long * short * scale**2, rel=0.02)
