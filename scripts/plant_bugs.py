"""Plant one bug at a time in a copy of the code and check that the tests notice.

Coverage only says that a line ran. This says that a test would fail if the line were wrong. Every
file has to be caught by its own tests, so only those are run.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = [f"tests/site/{name}.test.js" for name in ("adapt", "shipped", "words")]
BUGS = [
    ("a tray is the average of its patches", "adapt", "self.layers(patches).sum(dim=-2) / 100", "self.layers(patches).mean(dim=-2)"),
    ("vague forecasts cost nothing", "adapt", "2 * density - 1 / math.sqrt(math.pi)", "2 * density - z.abs()"),
    ("scales are taken as exact", "adapt", "torch.diag_embed(self.error(grams) ** 2)", "1e-4 * torch.eye(grams.shape[-1], dtype=grams.dtype)"),
    ("surprises are ignored", "adapt", "if not self.training:", "if False:"),
    ("ranges leave out what no weighing can remove", "adapt", "(variance.clamp(min=1e-6) + self.error(mean) ** 2)", "variance.clamp(min=1e-6)"),
    ("trays can weigh less than nothing", "adapt", "mean = nn.functional.softplus(mean, beta=8)", "mean = mean + 0"),
    ("new trays see each other", "adapt", "hidden[:, :known] = False", "hidden[:] = False"),
    ("trays that look alike count as strangers", "adapt", "own**2 * torch.exp(-far / bend)", "0 * far"),
    ("the level of a kitchen taken as known", "adapt", "return level**2 + own**2", "return own**2"),
    ("looks not on the scale of the kitchen", "adapt", "whole / (whole.std(correction=0) + 1e-6)", "whole"),
    ("held-out plates served in practice", "learn", "np.isin(kinds, today) & allowed", "np.isin(kinds, today)"),
    ("every kind of food on every day", "learn", "np.isin(kinds, today)", "np.isin(kinds, here)"),
    ("plates with the grams of others", "train", "nutrition5k().grams.to_numpy()[rows]", "nutrition5k().grams.to_numpy()[rows[:, ::-1]]"),
    ("few and many swapped", "mix", "r[r.index <= FEW]", "r[r.index > FEW]"),
    ("own trays left out of the race", "trial", '("both", "closed", look)', '("both", "closed", None)'),
    ("asked about a day that was weighed", "learn", "trays[torch.arange(days) != day].flatten()", "trays.flatten()"),
    ("halls never lean to light or heavy trays", "learn", "kept = (lean + luck)", "kept = (0 * lean + luck)"),
    ("food weighs the same in every hall", "learn", "heavier = torch.exp(scale", "heavier = torch.exp(0 * scale"),
    ("the look of the hall stays in new photos", "learn", "shown - middle, unseen - middle", "shown - middle, unseen"),
    ("the blind model sees the scale", "learn", "if blind:", "if False:"),
    ("training goes uphill", "learn", "loss.backward()", "(-loss).backward()"),
    ("the laptop gets no rest", "learn", "time.sleep(rest * (", "time.sleep(0 * ("),
    ("extra tokens read as patches", "features", "tokens[:, model.num_prefix_tokens :]", "tokens[:, : -model.num_prefix_tokens]"),
    ("portrait photos turned the wrong way", "features", "Image.Transpose.ROTATE_90", "Image.Transpose.ROTATE_270"),
    ("rows and columns swapped", "features", "rows, columns = GRID", "columns, rows = GRID"),
    ("colours not scaled", "features", "- MEAN) / STD)", "- MEAN))"),
    ("the camera stand may weigh something", "density", "loss = loss + grams_at[:, edge].sum(dim=1).mean() / 20", "loss = loss + 0"),
    ("first days held out instead of last", "density", "days[first:]", "days[: len(days) - first]"),
    ("recording errors kept", "data", "between(1, MOST_GRAMS)", "between(1, 1e9)"),
    ("bread forgotten", "data", '("First", "Second", "Side", "Bread")', '("First", "Second", "Side")'),
    ("before and after swapped", "data", '(("full", "before"), ("left", "after"))', '(("left", "before"), ("full", "after"))'),
    ("final days used for building", "data", "days[: len(days) // 2]", "days[len(days) // 2 :]"),
    ("eating does not make a plate lighter", "kitchens", "float(dish.share[inside][~gone_here].sum())", "1.0"),
    ("eaten food stays in the photo", "kitchens", "gone[inside] = gone_here", "gone[inside] = False"),
    ("a tray weighs its last plate", "kitchens", "total += grams", "total = grams"),
    ("plates cut off at the edge", "kitchens", "rng.uniform(min(s / 2, WIDTH / 2)", "rng.uniform(min(0, WIDTH / 2)"),
    ("shares do not add up to one", "kitchens", "share / share.sum()", "share"),
    ("asks for a tray it knows", "pick", "gain[torch.isin(can_weigh, weighed)] = -1", "gain = gain + 0"),
    ("forgets what the weighed trays taught", "pick", " - half[:, matter].mT @ half[:, can_weigh]", ""),
    ("order ignores the estimates", "pick", 'np.argsort(guess, kind="stable")', "np.arange(len(guess))"),
    ("average instead of middle", "rivals", "np.median(grams) if", "np.mean(grams) if"),
    ("one weighing believed fully", "rivals", "size = trust * np", "size = 0 * np"),
    ("level counted twice", "rivals", "np.eye(len(grams)), grams - level)", "np.eye(len(grams)), grams)"),
    ("guesses below zero", "rivals", "np.clip(level + across @ weights, 0, None)", "level + across @ weights"),
    ("fine-tuning spoils the model", "rivals", "model.usual.detach().clone()", "model.usual.detach()"),
    ("the same days weighed every time", "trial", "rng.permutation(names)[:", "names[:"),
    ("the look of the room stays in", "trial", "small - small.mean((0, 1))", "small"),
    ("copies that disagree count as sure", "trial", " + means.var(axis=0)", ""),
    ("settings for few trays end too early", "trial", "len(seen) <= FEW", "len(seen) < FEW"),
    ("a rival peeks at all weights", "trial", "same_guess(grams, len(new)", "same_guess(kitchen.grams, len(new)"),
    ("building looks at the final days", "scores", 'early if name.endswith("early") else ~early', "early | ~early"),
    ("each count weighs other trays", "scores", "forecasts(models, kitchen, order[:k], new", "forecasts(models, kitchen, order[len(order) - k :], new"),
    ("range too narrow when checked", "scores", "per_day(off <= REACH * spread)", "per_day(off <= spread)"),
    ("quiet days count as much as busy ones", "scores", "sum=part[value] * part.trays", "sum=part[value] * part.trays.mean()"),
    ("trays needed not on a log scale", "summarize", "np.expm1(low + share * (high - low))", "np.expm1(low) + share * (np.expm1(high) - np.expm1(low))"),
    ("days of one kitchen count as independent", "summarize", '"kitchen" if many else "day"', '"day"'),
    ("better and worse swapped", "summarize", "self.again[rival, weighed] - self.again[best, weighed]", "self.again[best, weighed] - self.again[rival, weighed]"),
    ("emptiest called fullest", "pick_trays", "np.argsort(-guess[pool]", "np.argsort(guess[pool]"),
    ("the chooser learns no weights", "pick_trays", "[grams[chosen] / UNIT]", "[0.0]"),
    ("rivals get their worst settings", "tune", "return options[int(np.argmin(errors))]", "return options[int(np.argmax(errors))]"),
    ("one scale for all weights", "build_site", "np.abs(values).max(axis=0) / 127", "np.abs(values).max(axis=0) * 0 + np.abs(values).max() / 127"),
    ("any runtime accepted", "build_site", "!= RUNTIME_SHA512", '== ""'),
    ("sample shows a final day", "build_site", '(trays.state == "left") & trays.block.isin(early_days(trays))]', 'trays.state == "left"]'),
    ("trays without a weight kept", "data", "min(food) > 0", "min(food) > -9"),
    ("labels that disagree kept", "data", "max(sums) - min(sums) < 1", "True"),
    ("drinks counted as food", "data", "not in DRINKS]", "is not None]"),
    ("photos from the side", "download", "_(0[12])_Color", "_(0[1-8])_Color"),
    ("masks blurred", "download", "Image.Resampling.NEAREST", "Image.Resampling.BILINEAR"),
    ("half a file kept", "download", 'partial = path.with_suffix(path.suffix + ".part")', "partial = path"),
    ("photos keep what they have in common", "adapt.js", "value - middle[i % size] / count", "value"),
    ("photos changed in place", "adapt.js", "photo.map((value, i) =>", "photo.forEach((value, i) => (photo[i] = value - middle[i % size] / count)) ?? photo.map((value, i) => 0 *"),
    ("surprises ignored in the browser", "adapt.js", "(model.belief + total) / (model.belief + missed.length)", "1"),
    ("trays that look alike count as strangers", "adapt.js", "size ** 2 * Math.exp(-far / bend)", "0"),
    ("the level of a kitchen taken as known", "adapt.js", "return level ** 2 + ", "return "),
    ("looks not on the scale of the kitchen", "adapt.js", "value / (spread + 1e-6)", "value"),
    ("weighing error ignored", "adapt.js", "(i === j ? errorAt(model, weighed[i].grams / UNIT) ** 2 : 0)", "0"),
    ("copies that disagree count as sure", "adapt.js", " + (means[i] - mean) ** 2", ""),
    ("less than nothing on a tray", "adapt.js", "softplus(usual[i] + dot(half, missed), 8)", "usual[i] + dot(half, missed)"),
    ("asks for a tray it knows", "adapt.js", ".find((i) => !done.has(i))", ".find((i) => i >= 0)"),
    ("sorted from heavy to light", "adapt.js", "first[a] - first[b]", "first[b] - first[a]"),
    ("smooth step upside down", "adapt.js", "x >= 0 ? 1 - tail : tail", "x >= 0 ? tail : 1 - tail"),
    ("formulas in names run in a spreadsheet", "words.js", "text = `'${text}`", "text = `${text}`"),
    ("quotes break the table", "words.js", '.replaceAll(\'"\', \'""\')', ""),
    ("every wrong file named", "words.js", "names.slice(0, most)", "names"),
]  # fmt: skip


def place(file):
    """The file a bug goes into and the tests that have to notice it."""
    if file.endswith(".js"):
        return Path("web") / file, SITE
    module = Path("src/plate_waste_estimator") / f"{file}.py"
    script = Path("scripts") / ("score.py" if file == "scores" else f"{file}.py")
    return module if (ROOT / module).exists() else script, [f"tests/whitebox/test_{file}.py"]


def is_caught(bug):
    name, file, right, wrong = bug
    path, tests = place(file)
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder)
        for part in ("src", "scripts", "tests"):
            shutil.copytree(ROOT / part, copy / part, ignore=shutil.ignore_patterns("__pycache__"))
        (copy / "web").mkdir()
        for part in ("pyproject.toml", "package.json", "web/adapt.js", "web/words.js", "web/models.json"):
            shutil.copy(ROOT / part, copy / part)
        (copy / path).write_text((copy / path).read_text().replace(right, wrong))
        command = (["node", "--test"] if file.endswith(".js") else
                   [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"])
        environment = {**os.environ, "PYTHONPATH": str(copy / "src"), "OMP_NUM_THREADS": "1"}
        result = subprocess.run([*command, *tests], cwd=copy, env=environment, capture_output=True,
                                text=True, check=False)
    if result.returncode not in (0, 1) or "error during collection" in result.stdout:
        raise SystemExit(f"{name}: the tests did not run\n{result.stdout}{result.stderr}")
    return result.returncode == 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1, help="more is faster and hotter")
    parser.add_argument("--only", default="", help="plant only bugs whose name or file contains this")
    options = parser.parse_args()
    bugs = [bug for bug in BUGS if options.only in bug[0] or options.only in bug[1]]
    for name, file, right, _ in bugs:
        found = (ROOT / place(file)[0]).read_text().count(right)
        if found != 1:
            raise SystemExit(f"{name}: the line to break appears {found} times in {place(file)[0]}")
    with ThreadPoolExecutor(options.workers) as pool:
        caught = []
        for bug, found in zip(bugs, pool.map(is_caught, bugs)):
            caught.append(found)
            print(f"{'caught' if found else 'MISSED':8}{bug[1]:12}{bug[0]}", flush=True)
    print(f"{sum(caught)} of {len(caught)} planted bugs caught")
    sys.exit(not all(caught))


if __name__ == "__main__":
    main()
