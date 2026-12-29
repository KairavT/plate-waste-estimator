"""From a photo to patches."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from plate_waste_estimator.features import (
    GRID,
    HEIGHT,
    MEAN,
    STD,
    WIDTH,
    embed,
    fit,
    halve,
    to_array,
)


@pytest.mark.parametrize("size", [(640, 480), (480, 640), (1000, 300), (50, 50)])
def test_any_photo_fits_the_frame_whole(size):
    photo = Image.new("RGB", size, (200, 0, 0))
    framed = np.asarray(fit(photo), float)
    assert framed.shape == (HEIGHT, WIDTH, 3)
    red = (framed[..., 0] > 190) & (framed[..., 1] < 30)
    long, short = max(size), min(size)
    scale = min(WIDTH / long, HEIGHT / short)
    assert red.sum() == pytest.approx(long * short * scale**2, rel=0.02)


def test_halving_averages_neighbouring_patches():
    rows, columns = GRID
    grid = torch.arange(rows * columns * 3.0).reshape(rows, columns, 3)
    small = halve(grid.reshape(1, rows * columns, 3))[0].reshape(rows // 2, columns // 2, 3)
    for r, c in ((0, 0), (4, 7), (rows // 2 - 1, columns // 2 - 1)):
        assert torch.allclose(small[r, c], grid[2 * r : 2 * r + 2, 2 * c : 2 * c + 2].mean((0, 1)))


def test_portrait_photos_are_turned_the_way_the_website_turns_them():
    photo = Image.new("RGB", (300, 400), "blue")
    photo.paste("red", (0, 0, 300, 100))  # the top of a portrait photo ends up on the left
    framed = np.asarray(fit(photo))
    assert framed[HEIGHT // 2, 10, 0] > 200 and framed[HEIGHT // 2, -10, 2] > 200


def test_see_through_and_grey_photos_can_be_read():
    for mode in ("RGBA", "L", "P", "CMYK"):
        assert np.asarray(fit(Image.new(mode, (40, 30)))).shape == (HEIGHT, WIDTH, 3)


def test_colours_are_shifted_like_the_ones_the_model_was_trained_on():
    array = to_array(Image.new("RGB", (WIDTH, HEIGHT), (255, 0, 51)))
    assert array.shape == (3, HEIGHT, WIDTH)
    assert array[:, 5, 7] == pytest.approx((np.array([1, 0, 0.2]) - MEAN) / STD)


class Eye:
    """Stands in for the image model: two extra tokens, then the average colour of the photo."""

    num_prefix_tokens = 2

    def __init__(self):
        self.batches = []

    def forward_features(self, photos):
        self.batches.append(len(photos))
        colour = photos.mean((2, 3))[:, None].expand(-1, 4, -1)
        return torch.cat([torch.full((len(photos), 2, 3), 99.0), colour], dim=1)


def test_photos_come_back_in_order_without_the_extra_tokens(tmp_path, monkeypatch):
    naps, clock = [], iter(range(100))
    monkeypatch.setattr("plate_waste_estimator.features.time",
                        SimpleNamespace(sleep=naps.append, monotonic=lambda: next(clock)))
    photos = [Image.new("RGB", (WIDTH, HEIGHT), (10 * i, 0, 0)) for i in range(5)]
    photos[3].save(tmp_path / "three.png")
    eye = Eye()
    out = embed([*photos[:3], tmp_path / "three.png", photos[4]], eye, "cpu", batch=2, rest=3)
    assert out.shape == (5, 4, 3) and eye.batches == [2, 2, 1] and naps == [3, 3, 3]
    red = out[:, 0, 0] * STD[0] + MEAN[0]
    assert red == pytest.approx(np.arange(5) * 10 / 255, abs=1e-4)
