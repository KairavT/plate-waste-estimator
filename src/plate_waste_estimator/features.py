"""Turn photos into patch features with a frozen DINOv2, gently enough not to heat a laptop."""

import time
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

MODEL = "vit_small_patch14_reg4_dinov2.lvd142m"
HEIGHT, WIDTH, PATCH = 336, 448, 14
GRID = (HEIGHT // PATCH, WIDTH // PATCH)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_model(device):
    model = timm.create_model(MODEL, pretrained=True, num_classes=0, img_size=(HEIGHT, WIDTH))
    return model.eval().to(device)


def fit(image):
    """The whole photo inside a 4:3 frame, with grey where it does not reach."""
    image = image.convert("RGB")
    if image.height > image.width:
        image = image.transpose(Image.Transpose.ROTATE_90)
    scale = min(WIDTH / image.width, HEIGHT / image.height)
    size = (round(image.width * scale), round(image.height * scale))
    frame = Image.new("RGB", (WIDTH, HEIGHT), (124, 116, 104))
    place = ((WIDTH - size[0]) // 2, (HEIGHT - size[1]) // 2)
    frame.paste(image.resize(size, Image.Resampling.BICUBIC), place)
    return frame


def to_array(image):
    return ((np.asarray(image, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


def embed(images, model, device, batch=16, rest=1.0):
    """Patch features of each image. Rests for `rest` times as long as it works."""
    out = []
    for start in range(0, len(images), batch):
        began = time.monotonic()
        arrays = []
        for image in images[start : start + batch]:
            if isinstance(image, (str, Path)):
                with Image.open(image) as opened:
                    image = fit(opened)
            arrays.append(to_array(image))
        with torch.inference_mode():
            tokens = model.forward_features(torch.from_numpy(np.stack(arrays)).to(device))
            out.append(tokens[:, model.num_prefix_tokens :].float().cpu().numpy())
        time.sleep(rest * (time.monotonic() - began))
    return np.concatenate(out)


def halve(patches):
    """Average every 2 by 2 patches: a quarter of the work and hardly less to see."""
    *before, count, size = patches.shape
    rows, columns = GRID
    assert count == rows * columns
    grid = patches.reshape(*before, rows // 2, 2, columns // 2, 2, size)
    return grid.mean((-4, -2)).reshape(*before, count // 4, size)
