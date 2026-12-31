"""Download the sets of weighed food photos into data/. Safe to stop and run again.

nutrition5k  the overhead photos only (about 1.5 GB of the 181 GB release), CC BY 4.0
flic         trays from an Italian canteen, before and after lunch, CC BY 4.0
lefood       Indonesian dishes, before and after eating, CC BY 4.0. The site only lets people
             download it: open https://data.mendeley.com/datasets/cchsk79jkt, press "Download
             All" and pass the zip with --lefood-zip
fpb          set meals on trays from a lab in Kazakhstan, the validation part of the Food Portion
             Benchmark, only the photos from above. CC BY-NC 4.0: not for commercial use
"""

import argparse
import io
import json
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi
from PIL import Image

DATA = Path(__file__).parent.parent / "data"
BUCKET = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
DRIVE = "https://drive.google.com"
FLIC_FILES = {
    "FLIC_grams.csv": "13qeT_HkINyJTS9MvBlNdQJCTSBji1Tz4",
    "FLIC_menu.csv": "1l1PVP_vF7LInNC5s73olHls1uBjYREJD",
    "LICENSE.txt": "1v4cJEQhQdpXgM6jZhJ3rRqfiU1Jrj1NI",
}
FLIC_FOLDERS = {
    "left_images": "1SWRvqZSsOF5TzD86HyOasMQmb5ob9bbw",
    "full_images": "1sJE5VRF5vGtUQLDchSwhZBt3GghsEYKd",
    "full_masks": "1PgM69pApNpDVHxsR5Zbvo5AU7b-i04u9",
    "left_masks": "1FKUTX0E_V9_pmx3cbt0P-TSkEkNtgIg_",
}
FPB = "https://huggingface.co/{}datasets/issai/Food_Portion_Benchmark/{}/53fcacf4b9dbe24c1c6ffa5a2cdb9d8c502e482f"
FPB_ABOVE = re.compile(r"(set\d+_[a-z]+_\d\d[A-Z][a-z]+)_(0[12])_Color")  # cameras 5 to 8 look from the side
LONGEST = 1280  # photos are kept no larger than this, which is more than the model looks at
CONTEXT = ssl.create_default_context(cafile=certifi.where())


def get(url, tries=5):
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=60, context=CONTEXT) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            if attempt == tries - 1:
                raise
        except (OSError, TimeoutError):
            if attempt == tries - 1:
                raise
        time.sleep(3 * 2**attempt)


def shrink(content, mask):
    image = Image.open(io.BytesIO(content))
    out = io.BytesIO()
    scale = min(1, LONGEST / max(image.size))
    size = tuple(round(side * scale) for side in image.size)
    if mask:
        image.resize(size, Image.Resampling.NEAREST).save(out, "PNG")
    else:
        image.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(out, "JPEG", quality=92)
    return out.getvalue()


def save(job):
    url, path, kind = job
    if path.exists():
        return True
    content = get(url)
    if content is None:
        return False
    if kind != "raw":
        content = shrink(content, kind == "mask")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    partial.write_bytes(content)
    partial.rename(path)
    return True


def nutrition5k():
    root = DATA / "nutrition5k"
    names = ["metadata/dish_metadata_cafe1.csv", "metadata/dish_metadata_cafe2.csv"]
    names += [f"dish_ids/splits/depth_{part}_ids.txt" for part in ("train", "test")]
    for name in names:
        save((f"{BUCKET}/{name}", root / Path(name).name, "raw"))
    dishes = [d for part in ("train", "test")
              for d in (root / f"depth_{part}_ids.txt").read_text().split()]
    return [(f"{BUCKET}/imagery/realsense_overhead/{dish}/rgb.png",
             root / "photos" / f"{dish}.jpg", "photo") for dish in dishes]


def flic():
    root = DATA / "flic"
    download = DRIVE + "/uc?export=download&id="
    for name, key in FLIC_FILES.items():
        save((download + key, root / name, "raw"))
    jobs = []
    for folder, key in FLIC_FOLDERS.items():
        page = get(f"{DRIVE}/embeddedfolderview?id={key}#list").decode()
        found = re.findall(r'/file/d/([\w-]+)/.*?flip-entry-title">([\w.-]+)<', page, re.DOTALL)
        mask = folder.endswith("masks")
        for file, name in found:
            path = root / folder / (name if mask else f"{Path(name).stem}.jpg")
            jobs.append((download + file, path, "mask" if mask else "photo"))
    return jobs


def lefood(archive):
    root = DATA / "lefood"
    (root / "photos").mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(archive) as files:
        for info in files.infolist():
            name = Path(info.filename).name  # the folders inside the zip are not needed
            if name.lower().endswith((".jpg", ".jpeg")):
                (root / "photos" / name).write_bytes(shrink(files.read(info), mask=False))
                count += 1
            elif name == "data_original.xlsx":
                (root / name).write_bytes(files.read(info))
    print(f"lefood: {count} photos")


def fpb():
    """The labels of both cameras above the tray, but only one photo of each tray."""
    root, files = DATA / "fpb", FPB.format("", "resolve") + "/"
    save((files + "FPB_Dataset/RGB/data.yaml", root / "data.yaml", "raw"))
    listed = json.loads(get(FPB.format("api/", "revision")))["siblings"]
    jobs, trays = [], set()
    for path in sorted(file["rfilename"] for file in listed):
        folder, name = path.rsplit("/", 1) if "/" in path else ("", path)
        found = FPB_ABOVE.match(name)
        if folder != "FPB_Dataset/RGB/val/images" or not found:
            continue
        tray, view = found.groups()
        url = files + urllib.parse.quote(path)
        label = url.replace("/images/", "/labels/").rsplit(".", 1)[0] + ".txt"
        jobs.append((label, root / "labels" / f"{tray}_{view}.txt", "raw"))
        if tray not in trays:
            jobs.append((url, root / "photos" / f"{tray}.jpg", "photo"))
        trays.add(tray)
    return jobs


SETS = {"nutrition5k": nutrition5k, "flic": flic, "fpb": fpb}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", nargs="*", default=list(SETS))
    parser.add_argument("--at-once", type=int, default=6)
    parser.add_argument("--lefood-zip", type=Path)
    options = parser.parse_args()
    if not set(options.sets) <= set(SETS):
        parser.error("the sets are " + ", ".join(SETS) + ", and lefood with --lefood-zip")
    if options.lefood_zip:
        if not zipfile.is_zipfile(options.lefood_zip):
            parser.error(f"{options.lefood_zip} is not a zip file")
        return lefood(options.lefood_zip)
    for name in options.sets:
        jobs = SETS[name]()
        with ThreadPoolExecutor(options.at_once) as pool:
            saved = sum(pool.map(save, jobs))
        print(f"{name}: {saved} of {len(jobs)} files", flush=True)


if __name__ == "__main__":
    main()
