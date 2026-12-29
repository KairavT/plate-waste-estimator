"""Packing for the website."""

import io
import json

import build_site
import numpy as np
import onnx
import onnxruntime
import pandas as pd
import pytest
from onnx import TensorProto, helper, numpy_helper


def test_rounding_the_weights_saves_space_and_hardly_moves_the_answer(tmp_path):
    rng = np.random.default_rng(0)
    big = rng.normal(size=(300, 200)).astype(np.float32) * np.geomspace(0.001, 100, 200, dtype=np.float32)
    small = rng.normal(size=(200, 5)).astype(np.float32)
    x, y = (helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name, shape in (("x", [1, 300]), ("y", [1, 200])))
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "big"], ["y"]),
         helper.make_node("MatMul", ["y", "small"], ["z"])], "g", [x],
        [y, helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 5])],
        [numpy_helper.from_array(big, "big"), numpy_helper.from_array(small, "small")])
    path = tmp_path / "m.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), path)
    size, photo = path.stat().st_size, rng.normal(size=(1, 300)).astype(np.float32)
    run = lambda: onnxruntime.InferenceSession(str(path)).run(None, {"x": photo})[0]
    before = run()
    build_site.shrink(path)
    assert path.stat().st_size < 0.35 * size
    # every column has a scale of its own, so the light columns stay as exact as the heavy ones
    assert (np.abs(run() - before) < 0.01 * np.abs(big).max(axis=0) * np.sqrt(300)).all()


def test_a_changed_browser_runtime_is_refused(tmp_path, monkeypatch):
    (tmp_path / "ort").mkdir()
    monkeypatch.setattr(build_site, "WEB", tmp_path)
    monkeypatch.setattr(build_site.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"other"))
    with pytest.raises(SystemExit, match="not the file it should be"):
        build_site.runtime()
    assert not list((tmp_path / "ort").iterdir())


def test_the_sample_never_shows_a_day_of_the_final_score(tmp_path, monkeypatch):
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"x")
    rows = [{"block": f"d{day}", "state": state, "photo": photo, "grams": 10.0 * day * tray}
            for day in range(1, 7) for state in ("left", "full") for tray in range(4)]
    monkeypatch.setattr(build_site, "flic", lambda: pd.DataFrame(rows))
    monkeypatch.setattr(build_site, "WEB", tmp_path)
    build_site.sample(3)
    listed = json.loads((tmp_path / "sample" / "trays.json").read_text())
    assert [tray["grams"] for tray in listed] == [0, 30, 60]  # day 3, the most varied of the first 3
    assert sorted(p.name for p in (tmp_path / "sample").glob("*.jpg")) == [t["name"] for t in listed]
