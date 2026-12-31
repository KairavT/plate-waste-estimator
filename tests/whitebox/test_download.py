"""Downloading, without the internet."""

import io
import json
import urllib.error
import zipfile
from pathlib import Path

import download
import numpy as np
import pytest
from PIL import Image


def packed(size=(4000, 3000), form="JPEG", mode="RGB"):
    out = io.BytesIO()
    Image.new(mode, size, 1 if mode == "L" else "red").save(out, form)
    return out.getvalue()


def test_photos_shrink_and_small_ones_stay():
    for size, expected in (((4000, 3000), (1280, 960)), ((600, 2560), (300, 1280)), ((90, 50), (90, 50))):
        assert Image.open(io.BytesIO(download.shrink(packed(size), mask=False))).size == expected


def test_shrinking_a_mask_invents_no_new_labels():
    labels = np.random.default_rng(0).choice([0, 1, 4], (1500, 2000)).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(labels).save(out, "PNG")
    small = np.asarray(Image.open(io.BytesIO(download.shrink(out.getvalue(), mask=True))))
    assert small.shape == (960, 1280) and set(np.unique(small)) == {0, 1, 4}


def test_files_are_saved_once_and_never_half(tmp_path, monkeypatch):
    asked, path = [], tmp_path / "photos" / "a.jpg"
    monkeypatch.setattr(download, "get", lambda url: asked.append(url) or packed((30, 20)))
    assert download.save(("one", path, "photo")) and download.save(("one", path, "photo"))
    assert asked == ["one"] and [p.name for p in path.parent.iterdir()] == ["a.jpg"]
    monkeypatch.setattr(download, "get", lambda url: b"not a photo")
    with pytest.raises(OSError):
        download.save(("two", tmp_path / "b.jpg", "photo"))
    assert not (tmp_path / "b.jpg").exists()
    monkeypatch.setattr(download, "get", lambda url: None)
    assert not download.save(("gone", tmp_path / "c.jpg", "photo"))


def test_an_interrupted_file_is_fetched_again(tmp_path, monkeypatch):
    path, write = tmp_path / "a.csv", Path.write_bytes

    def pulled_plug(self, content):
        write(self, content[:3])
        raise KeyboardInterrupt

    monkeypatch.setattr(download, "get", lambda url: b"all of it")
    with monkeypatch.context() as broken, pytest.raises(KeyboardInterrupt):
        broken.setattr(Path, "write_bytes", pulled_plug)
        download.save(("u", path, "raw"))
    assert not path.exists()
    assert download.save(("u", path, "raw")) and path.read_bytes() == b"all of it"


def test_a_shaky_connection_is_tried_again_and_a_missing_file_is_not(monkeypatch):
    waits, answers = [], []

    def answer(request, **_):
        found = answers.pop(0)
        if isinstance(found, Exception):
            raise found
        return io.BytesIO(found)

    monkeypatch.setattr(download.urllib.request, "urlopen", answer)
    monkeypatch.setattr(download.time, "sleep", waits.append)
    failed = lambda code: urllib.error.HTTPError("u", code, "", {}, None)
    answers[:] = [TimeoutError(), failed(503), b"here"]
    assert download.get("http://x") == b"here" and waits == [3, 6]
    answers[:] = [failed(404)]
    assert download.get("http://x") is None
    answers[:] = [failed(500)] * 2
    with pytest.raises(urllib.error.HTTPError):
        download.get("http://x", tries=2)


def test_the_canteen_files_are_found_on_the_folder_page(tmp_path, monkeypatch):
    page = ('<a href="https://drive.google.com/file/d/{}/view"><div class="flip-entry-title">{}</div></a>\n'
            * 2).format("id-1", "2024_1_post.png", "id_2", "2024_2_post.png")
    monkeypatch.setattr(download, "DATA", tmp_path)
    monkeypatch.setattr(download, "save", lambda job: True)
    monkeypatch.setattr(download, "get", lambda url: page.encode())
    jobs = download.flic()
    assert len(jobs) == 8 and jobs[0][0].endswith("&id=id-1")
    assert jobs[0][1:] == (tmp_path / "flic/left_images/2024_1_post.jpg", "photo")
    assert jobs[-1][1:] == (tmp_path / "flic/left_masks/2024_2_post.png", "mask")


def test_the_indonesian_zip_is_unpacked_without_its_folders(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(download, "DATA", tmp_path)
    with zipfile.ZipFile(tmp_path / "set.zip", "w") as files:
        files.writestr("LeFood/before/a_bef.JPG", packed((40, 30)))
        files.writestr("../../outside.jpeg", packed((40, 30)))
        files.writestr("LeFood/data_original.xlsx", b"table")
        files.writestr("LeFood/readme.txt", b"no")
    download.lefood(tmp_path / "set.zip")
    found = {str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file()}
    assert found == {"set.zip", "lefood/photos/a_bef.JPG", "lefood/photos/outside.jpeg",
                     "lefood/data_original.xlsx"}
    assert "2 photos" in capsys.readouterr().out


def test_set_meals_take_one_photo_from_above_and_every_label(tmp_path, monkeypatch):
    part = "FPB_Dataset/RGB/{}/images/{}_Color_png.rf.0a.jpg"
    files = [part.format("val", f"set1_big_09Dec_0{view}") for view in (8, 5, 2, 1)]
    files += [part.format("val", "set2_small_03Feb_02"), part.format("train", "set3_big_09Dec_01"),
              part.format("val", "pizza_big_RGB_IMG_0567_7"), "README.md"]
    listed = json.dumps({"siblings": [{"rfilename": name} for name in files]}).encode()
    monkeypatch.setattr(download, "DATA", tmp_path)
    monkeypatch.setattr(download, "get", lambda url: listed if "/api/" in url else b"names: []")
    jobs = download.fpb()
    made = [str(path.relative_to(tmp_path / "fpb")) for _, path, _ in jobs]
    assert made == ["labels/set1_big_09Dec_01.txt", "photos/set1_big_09Dec.jpg",
                    "labels/set1_big_09Dec_02.txt", "labels/set2_small_03Feb_02.txt",
                    "photos/set2_small_03Feb.jpg"]
    assert jobs[0][0].endswith("/val/labels/set1_big_09Dec_01_Color_png.rf.0a.txt")
    assert jobs[1][0].endswith(files[3]) and (tmp_path / "fpb" / "data.yaml").exists()
