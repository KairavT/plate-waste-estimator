"""Made-up dining halls to practise on.

Each one has its own camera, light, trays, plates and menu. The food is cut out of Nutrition5k
photos, partly eaten, and put on plain round plates, so the grams on every tray are known. The
grams map says how much of a plate's weight sits where, which is how a half-eaten plate gets a
weight of its own.
"""

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from plate_waste_estimator.features import GRID, HEIGHT, PATCH, WIDTH


@dataclass
class Dish:
    """Food lifted off its plate. `share` is how much of the grams each pixel holds."""

    pixels: np.ndarray
    share: np.ndarray
    plate: np.ndarray
    grams: float


@dataclass
class Look:
    zoom: float
    plates: tuple
    table: np.ndarray
    tray: np.ndarray | None
    lean: np.ndarray
    light: np.ndarray
    gamma: float
    blur: float
    noise: float
    quality: int
    clutter: float
    turned: float


def new_look(rng):
    zoom = float(np.exp(rng.uniform(np.log(0.42), np.log(1.25))))
    most = 1 if zoom > 0.95 else 2 if zoom > 0.75 else 3 if zoom > 0.6 else 4

    def colour(low, high):
        strong = rng.choice([0.1, 0.4, 1.0])  # mostly greys and browns, some bright plastic
        return rng.uniform(low, high) * (1 - strong) + rng.uniform(low, high, 3) * strong

    return Look(
        zoom=zoom,
        plates=(1, most),
        table=np.clip(colour(10, 235), 0, 255),
        tray=np.clip(colour(20, 250), 0, 255) if rng.random() < 0.6 and zoom < 0.95 else None,
        lean=rng.normal(0, 1, 2) * rng.choice([2e-5, 2.5e-4]),
        light=rng.uniform(0.75, 1.15) * (1 + rng.normal(0, 0.06, 3)),
        gamma=float(np.exp(rng.normal(0, 0.18))),
        blur=float(rng.choice([0, 0.5, 1.0])),
        noise=float(rng.uniform(0, 7)),
        quality=int(rng.integers(45, 95)),
        clutter=float(rng.uniform(0, 0.8)),
        turned=float(rng.normal(0, 6)),
    )


def grow(patches):
    """The same patches and their neighbours."""
    padded = np.pad(patches, 1)
    return np.any([padded[1 + r : padded.shape[0] - 1 + r, 1 + c : padded.shape[1] - 1 + c]
                   for r in (-1, 0, 1) for c in (-1, 0, 1)], axis=0)


def lift(photo, weights, grams, kept=0.97):
    """Cut the food out of a photo, using the patches that hold nearly all of the grams."""
    order = np.sort(weights.ravel())[::-1]
    held = weights >= order[np.searchsorted(np.cumsum(order), kept * order.sum())]
    around = grow(grow(held))
    rows, columns = np.flatnonzero(around.any(axis=1)), np.flatnonzero(around.any(axis=0))
    grid = (slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1))
    held, around, weights = held[grid], around[grid], weights[grid]
    size = (held.shape[1] * PATCH, held.shape[0] * PATCH)
    corner = (columns[0] * PATCH, rows[0] * PATCH)
    pixels = np.asarray(photo.crop((*corner, corner[0] + size[0], corner[1] + size[1])), np.float32)

    def spread(values):
        image = Image.fromarray(values.astype(np.float32))
        return np.asarray(image.resize(size, Image.BILINEAR), np.float32)

    food = spread(held)
    ring = pixels[(spread(around) > 0.5) & (food < 0.2)]
    if len(ring) < 50:
        ring = pixels.reshape(-1, 3)
    bright = ring[ring.sum(axis=1) >= np.median(ring.sum(axis=1))]
    share = np.clip(spread(weights), 0, None) * (food > 0.4)
    return Dish(np.dstack([pixels, 255 * food]), share / share.sum(), bright.mean(axis=0), grams)


def soft_noise(rng, cells, shape):
    small = rng.normal(0, 1, (cells, cells)).astype(np.float32)
    return np.asarray(Image.fromarray(small).resize(shape[::-1], Image.BICUBIC))


def serve(rng, dish, remaining, typical=118.0):
    """A round plate with part of the dish on it, as an RGBA image, and the grams left."""
    height, width = dish.share.shape
    rows, columns = np.nonzero(dish.share)
    centre = np.array([(rows.min() + rows.max()) / 2, (columns.min() + columns.max()) / 2])
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    away = np.hypot(y - centre[0], x - centre[1])
    radius = max(typical * rng.uniform(0.9, 1.15), 1.12 * away[dish.share > 0].max())
    side = int(2 * radius) + 6
    alpha = dish.pixels[..., 3] / 255
    colour = dish.pixels[..., :3].copy()
    grams = dish.grams
    if remaining < 0.99:
        angle = rng.uniform(0, 2 * np.pi)
        eaten = (x * np.cos(angle) + y * np.sin(angle)) / 60 + 0.8 * soft_noise(rng, 5, away.shape)
        inside = dish.share > 0
        ranks = np.argsort(eaten[inside])
        held = np.cumsum(dish.share[inside][ranks])
        gone_here = np.zeros(inside.sum(), bool)
        gone_here[ranks[held > remaining]] = True
        gone = np.zeros_like(inside)
        gone[inside] = gone_here
        gone = Image.fromarray(255 * gone.astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5))
        gone = np.asarray(gone, np.float32) / 255
        sauce = colour[inside].mean(axis=0)
        stain = np.clip(rng.uniform(-0.2, 0.5) + 0.35 * soft_noise(rng, 14, away.shape), 0, 0.75)
        smear = dish.plate + stain[..., None] * (sauce - dish.plate)
        colour = colour + gone[..., None] * (smear - colour)
        alpha = np.where(inside, alpha * (1 - gone) + gone * (stain > 0.05), alpha * (gone < 0.5))
        grams = dish.grams * float(dish.share[inside][~gone_here].sum())
    shade = 1 + 0.05 * np.cos(np.linspace(0, 2 * np.pi, side))[:, None] * rng.normal()
    row, column = np.mgrid[0:side, 0:side].astype(np.float32) - side / 2
    out = np.hypot(row, column) / radius
    rim = rng.uniform(0.68, 0.88)
    level = 1 + 0.05 * (out > rim) - 0.12 * np.exp(-(((out - rim) / 0.025) ** 2))
    level -= 0.25 * np.exp(-(((out - 1) / 0.02) ** 2))
    plate = np.clip(dish.plate * level[..., None] * shade[..., None], 0, 255)
    top, left = int(centre[0] - side / 2), int(centre[1] - side / 2)
    r0, r1 = max(0, -top), min(side, height - top)
    c0, c1 = max(0, -left), min(side, width - left)
    window = (slice(top + r0, top + r1), slice(left + c0, left + c1))
    part = alpha[window][..., None]
    plate[r0:r1, c0:c1] = plate[r0:r1, c0:c1] * (1 - part) + colour[window] * part
    edge = np.clip((1 - out) * radius, 0, 1) * 255
    return Image.fromarray(np.dstack([plate, edge]).astype(np.uint8), "RGBA"), grams


def places(rng, sizes, tries=60):
    """Where to put the plates so that none is cut off and they overlap as little as possible."""
    best, least = None, np.inf
    for _ in range(tries):
        spots = [(rng.uniform(min(s / 2, WIDTH / 2), max(WIDTH - s / 2, WIDTH / 2)),
                  rng.uniform(min(s / 2, HEIGHT / 2), max(HEIGHT - s / 2, HEIGHT / 2)))
                 for s in sizes]
        overlap = sum(max(0, (sizes[i] + sizes[j]) / 2 - np.hypot(spots[i][0] - spots[j][0],
                                                                 spots[i][1] - spots[j][1]))
                      for i in range(len(spots)) for j in range(i))
        if overlap < least:
            best, least = spots, overlap
        if least == 0:
            break
    return best


def background(rng, look):
    table = look.table + 9 * soft_noise(rng, 6, (HEIGHT, WIDTH))[..., None]
    image = Image.fromarray(np.clip(table, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(image)
    if look.tray is not None:
        x, y = rng.uniform(0, 0.12, 2) * (WIDTH, HEIGHT)
        right, low = WIDTH - rng.uniform(0, 0.12) * WIDTH, HEIGHT - rng.uniform(0, 0.12) * HEIGHT
        ground = tuple(int(c) for c in look.tray)
        rim = tuple(int(c * 0.85) for c in look.tray)
        draw.rounded_rectangle((x, y, right, low), 24, fill=ground, outline=rim, width=5)
    if rng.random() < look.clutter:  # cutlery
        for _ in range(rng.integers(1, 3)):
            grey = int(rng.uniform(120, 210))
            start = rng.uniform(0, 1, 2) * (WIDTH, HEIGHT)
            angle, long = rng.uniform(0, np.pi), 130 * look.zoom
            end = start + long * np.array([np.cos(angle), np.sin(angle)])
            draw.line((*start, *end), fill=(grey, grey, grey), width=max(2, int(9 * look.zoom)))
    if rng.random() < look.clutter:  # a napkin or a printed label
        size = 70 * look.zoom
        x, y = rng.uniform(0, WIDTH - size), rng.uniform(0, HEIGHT - size)
        draw.rectangle((x, y, x + size, y + size), fill=(236, 236, 232))
        if rng.random() < 0.5:
            cells = rng.random((9, 9)) < 0.5
            cell = size / 11
            for r, c in zip(*np.nonzero(cells)):
                corner = (x + (c + 1) * cell, y + (r + 1) * cell)
                draw.rectangle((*corner, corner[0] + cell, corner[1] + cell), fill=(25, 25, 25))
    return image


def photograph(rng, look, image):
    a, b = look.lean
    if abs(a) + abs(b) > 1e-4:
        cx, cy = WIDTH / 2, HEIGHT / 2
        w = 1 - a * cx - b * cy
        lens = (1 + cx * a, cx * b, cx * (w - 1), cy * a, 1 + cy * b, cy * (w - 1), a, b)
        fill = tuple(int(c) for c in look.table)
        image = image.transform(image.size, Image.PERSPECTIVE, lens, Image.BILINEAR, fillcolor=fill)
    if look.blur:
        image = image.filter(ImageFilter.GaussianBlur(look.blur))
    pixels = np.asarray(image, np.float32) / 255
    slope = np.linspace(-1, 1, WIDTH, dtype=np.float32)[None, :, None] * rng.normal(0, 0.05)
    pixels = np.clip(pixels * look.light * (1 + slope), 0, 1) ** look.gamma
    pixels = 255 * pixels + rng.normal(0, look.noise, pixels.shape[:2] + (1,))
    store = io.BytesIO()
    Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(store, "JPEG", quality=look.quality)
    return Image.open(store).convert("RGB")


def make_tray(rng, look, dishes, remaining):
    """One photo from this kitchen and the grams of food on it."""
    image, total = background(rng, look), 0.0
    served = [serve(rng, dish, part) for dish, part in zip(dishes, remaining)]
    sizes = [min(plate.width * look.zoom, HEIGHT * 0.99) for plate, _ in served]
    for (plate, grams), size, (x, y) in zip(served, sizes, places(rng, sizes)):
        plate = plate.rotate(look.turned + rng.uniform(0, 360), Image.BICUBIC)
        plate = plate.resize((int(size), int(size)), Image.LANCZOS)
        image.paste(plate, (int(x - size / 2), int(y - size / 2)), plate)
        total += grams
    return photograph(rng, look, image), total


def patch_grid(weights):
    return weights.reshape(GRID)


assert HEIGHT % PATCH == 0 and WIDTH % PATCH == 0
