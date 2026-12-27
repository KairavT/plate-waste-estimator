"""Pack the image model, the adapting models, the browser runtime and the sample for the website.

The image model's weights are stored in 8 bits each, which makes the download four times smaller. The
sums are still done in full precision. Run with --check to see what the rounding does to forecasts.
"""

import argparse
import base64
import hashlib
import io
import json
import shutil
import ssl
import tarfile
import urllib.request

import certifi
import numpy as np
import onnx
import onnxruntime
import torch
from expect import as_json
from onnx import helper, numpy_helper
from PIL import Image
from train import CACHE, load_models

from plate_waste_estimator.data import early_days, flic
from plate_waste_estimator.features import HEIGHT, MEAN, STD, WIDTH, fit, halve, load_model
from plate_waste_estimator.trial import blind_estimate

WEB = CACHE.parent.parent / "web"
KEPT = 64
RUNTIME = "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz"
RUNTIME_SHA512 = "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
RUNTIME_FILES = ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")


class Eye(torch.nn.Module):
    """From a photo, 0 to 255, to the patches the adapting models work with."""

    def __init__(self):
        super().__init__()
        known = np.load(CACHE / "directions.npz")
        self.eye = load_model("cpu")
        for name, value in (("mean", MEAN), ("std", STD), ("middle", known["mean"]),
                            ("axes", known["axes"][:, :KEPT])):
            self.register_buffer(name, torch.tensor(value))

    def forward(self, photo):
        tokens = self.eye.forward_features(((photo / 255 - self.mean) / self.std).permute(2, 0, 1)[None])
        return halve((tokens[0, self.eye.num_prefix_tokens :] - self.middle) @ self.axes)


def shrink(path):
    """Keep each large table of weights in 8 bits, with one scale per column."""
    model = onnx.load(path)
    graph, nodes = model.graph, []
    for weights in list(graph.initializer):
        values = numpy_helper.to_array(weights)
        if values.dtype != np.float32 or values.ndim != 2 or values.size < 20_000:
            continue
        scale = np.maximum(np.abs(values).max(axis=0) / 127, 1e-12).astype(np.float32)
        small = np.round(values / scale).astype(np.int8)
        graph.initializer.remove(weights)
        graph.initializer.append(numpy_helper.from_array(small, weights.name + "_small"))
        graph.initializer.append(numpy_helper.from_array(scale, weights.name + "_scale"))
        nodes.append(helper.make_node("DequantizeLinear", [weights.name + "_small",
                                      weights.name + "_scale"], [weights.name], axis=1))
    for node in reversed(nodes):
        graph.node.insert(0, node)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def pack(models):
    path = WEB / "eye.onnx"
    torch.onnx.export(Eye().eval(), (torch.rand(HEIGHT, WIDTH, 3) * 255,), str(path),
                      input_names=["photo"], output_names=["patches"], opset_version=18, dynamo=True,
                      external_data=False)
    shrink(path)
    (WEB / "models.json").write_text(json.dumps([as_json(model) for model in models]))
    print(f"image model: {path.stat().st_size / 1e6:.0f} MB")


def runtime():
    """The part of ONNX Runtime that runs the image model in a browser."""
    folder = WEB / "ort"
    if all((folder / name).exists() for name in RUNTIME_FILES):
        return
    secure = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(RUNTIME, context=secure) as answer:
        packed = answer.read()
    if base64.b64encode(hashlib.sha512(packed).digest()).decode() != RUNTIME_SHA512:
        raise SystemExit("The browser runtime is not the file it should be.")
    with tarfile.open(fileobj=io.BytesIO(packed)) as archive:
        for name in RUNTIME_FILES:
            (folder / name).write_bytes(archive.extractfile(f"package/dist/{name}").read())


def sample(count=12):
    """Trays from one of the early canteen days, never from the days kept for the final score."""
    trays = flic()
    left = trays[(trays.state == "left") & trays.block.isin(early_days(trays))]
    day = left.groupby("block").grams.agg(lambda g: g.std()).idxmax()
    chosen = left[left.block == day].iloc[:count]
    folder = WEB / "sample"
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir()
    listed = []
    for number, (photo, grams) in enumerate(zip(chosen.photo, chosen.grams), 1):
        name = f"tray-{number:02d}.jpg"
        shutil.copy(photo, folder / name)
        listed.append({"name": name, "grams": grams})
    (folder / "trays.json").write_text(json.dumps(listed))
    print(f"sample: {len(listed)} trays from {day}")


def check(models, count=24):
    """How far the rounded image model moves the forecasts, on early canteen trays."""
    trays = flic()
    use = (trays.state == "left") & trays.block.isin(early_days(trays))
    rows = np.flatnonzero(use)[:: int(use.sum()) // count][:count]
    before = halve(torch.from_numpy(np.load(CACHE / "flic.npy", mmap_mode="r")[rows]).float())
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    session = onnxruntime.InferenceSession(str(WEB / "eye.onnx"), options)
    after = []
    for photo in trays.photo.iloc[rows]:
        with Image.open(photo) as image:
            pixels = np.asarray(fit(image), np.float32)
        after.append(torch.from_numpy(session.run(None, {"photo": pixels})[0]))
    after = torch.stack(after)
    guesses = [np.mean([blind_estimate(m, m.points(x - x.mean((0, 1))).detach()) for m in models],
                       axis=0) for x in (before, after)]
    gaps = np.abs(guesses[0] - guesses[1])
    print(f"rounding moves a forecast by {gaps.mean():.1f} g on average, {gaps.max():.1f} g at most")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    models = [model for name, model in load_models().items() if name.startswith("closed")]
    if options.check:
        return check(models)
    WEB.mkdir(exist_ok=True)
    runtime()
    pack(models)
    sample()


if __name__ == "__main__":
    main()
