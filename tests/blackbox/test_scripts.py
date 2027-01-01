"""The commands in the README, run the way a reader would run them."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = sorted(path.name for path in (ROOT / "scripts").glob("*.py"))
PICKED = ("canteen-late", "canteen-late-full", "lefood", "lefood-full")
FINAL = (*PICKED, "fpb-full")


def script(root, name, *arguments):
    """Run it in a copy of the project, with the code of that copy, so that nothing here is touched."""
    command = [sys.executable, str(root / "scripts" / name), *arguments]
    environment = {**os.environ, "PYTHONPATH": str(root / "src"), "OMP_NUM_THREADS": "1"}
    return subprocess.run(command, capture_output=True, text=True, cwd=root, env=environment, check=False)


@pytest.fixture(scope="module")
def empty(tmp_path_factory):
    """The project as it comes from GitHub, before anything is downloaded."""
    root = tmp_path_factory.mktemp("project")
    for folder in ("scripts", "src", "results"):
        shutil.copytree(ROOT / folder, root / folder, ignore=shutil.ignore_patterns("__pycache__"))
    (root / "tests" / "site").mkdir(parents=True)
    table = pd.read_csv(root / "results" / "lefood.csv.gz")
    table[table.method != "reader"].to_csv(root / "results" / "without-reader.csv.gz", index=False)
    return root


WRONG = [
    ("score.py", [], "required"),
    ("score.py", ["nowhere"], "invalid choice"),
    ("score.py", ["trial-full"], "invalid choice"),
    ("score.py", ["lefood", "--draws", "many"], "invalid int"),
    ("pick_trays.py", ["nowhere"], "invalid choice"),
    ("train.py", ["nonsense"], "the models are blind-0"),
    ("tune.py", ["harder"], "unrecognized"),
    ("expect.py", ["more"], "unrecognized"),
    ("read_canteens.py", ["nowhere"], "the sets are flic, lefood, fpb"),
    ("download.py", ["nowhere"], "the sets are nutrition5k, flic, fpb"),
    ("download.py", ["--lefood-zip", "missing.zip"], "missing.zip is not a zip file"),
    ("summarize.py", ["best", "lefood"], "invalid choice"),
    ("mix.py", ["--draws", "many"], "invalid int"),
    ("summarize.py", ["both", "nowhere"], "no scores for nowhere"),
    ("summarize.py", ["both", "lefood", "--chart", "nowhere=Title"], "no scores for nowhere"),
    ("summarize.py", ["reader", "without-reader"], "reader was not scored in without-reader"),
    ("plant_bugs.py", ["--workers", "many"], "invalid int"),
]
RUN_ALL = """
import contextlib, io, json, runpy, sys, traceback
sys.path.insert(0, "scripts")
for name, *arguments in json.load(sys.stdin):
    sys.argv, out, err, code = [name, *arguments], io.StringIO(), io.StringIO(), 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            runpy.run_path(f"scripts/{name}", run_name="__main__")
        except SystemExit as stop:
            code = stop.code or 0
        except BaseException:
            code = 1
            traceback.print_exc()
    print(json.dumps([code, out.getvalue(), err.getvalue()]))
"""


@pytest.fixture(scope="module")
def answers(empty):
    """What each command prints. All run in one process, because loading torch takes seconds."""
    jobs = [[name, "--help"] for name in SCRIPTS] + [[name, *rest] for name, rest, _ in WRONG]
    environment = {**os.environ, "PYTHONPATH": str(empty / "src"), "OMP_NUM_THREADS": "1"}
    before = {p for p in empty.rglob("*") if "__pycache__" not in p.parts}
    result = subprocess.run([sys.executable, "-c", RUN_ALL], input=json.dumps(jobs), cwd=empty, text=True,
                            capture_output=True, env=environment, check=True)
    made = {p for p in empty.rglob("*") if "__pycache__" not in p.parts} - before
    lines = [json.loads(line) for line in result.stdout.splitlines()]
    return {tuple(job): line for job, line in zip(jobs, lines, strict=True)}, made


@pytest.mark.parametrize("name", SCRIPTS)
def test_help_explains_the_script(name, answers):
    code, out, err = answers[0][name, "--help"]
    assert code == 0, err
    assert out.startswith("usage:") and len(out.splitlines()) > 5


@pytest.mark.parametrize(("name", "arguments", "says"), WRONG)
def test_wrong_arguments_stop_with_a_reason(name, arguments, says, answers):
    code, _, err = answers[0][name, *arguments]
    assert code == 2, err
    assert "usage:" in err and says in err and "Traceback" not in err


def test_neither_starts_anything(answers):
    assert answers[1] == set()


@pytest.fixture(scope="module")
def rebuilt(empty):
    result = script(empty, "summarize.py", "both", *FINAL, "--chart", "canteen-late=One", "lefood")
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_the_summary_can_be_rebuilt_from_the_saved_scores(rebuilt, empty):
    assert rebuilt == (ROOT / "results" / "summary.md").read_text()
    assert (empty / "figures" / "trays-weighed.png").stat().st_size > 10_000


def test_every_kitchen_that_was_scored_can_be_summarized(empty):
    others = [p.name.removesuffix(".csv.gz") for p in (ROOT / "results").glob("*.csv.gz")
              if "picking" not in p.name and p.name.removesuffix(".csv.gz") not in FINAL]
    result = script(empty, "summarize.py", "both", *others)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("## ") == len(others) == 3


def test_the_readme_says_what_the_scores_say(rebuilt):
    readme = (ROOT / "README.md").read_text()
    tables = [line for line in rebuilt.splitlines() if line.startswith("| ") and "%" not in line]
    assert len(tables) > 30 and not [line for line in tables if line not in readme]
    late = rebuilt[rebuilt.index("5 weighed are worth") :].splitlines()
    worth, low, high = re.findall(r"(\d+) of its own trays \((\d+) to (\d+)\)", late[0])[0]
    assert f"worth {worth} weighed trays without it (95 percent interval {low} to {high})" in readme
    for rival, words in (("own trays only", "the canteen's own trays alone"), ("one factor", "one factor")):
        line = next(line for line in late if rival in line)
        gap, near, far = re.findall(r"[+-](\d+\.\d)", line)
        assert f"{gap} g closer than {words} ({near} to {far})" in readme


def test_the_third_kitchen_is_reported_as_it_was_scored(rebuilt):
    readme = (ROOT / "README.md").read_text()
    page = " ".join((ROOT / "web" / "index.html").read_text().split())
    third = rebuilt[rebuilt.index("## fpb-full") :]
    five = third[third.index("5 weighed are worth") :].splitlines()
    worth, low, high = re.findall(r"(\d+) of its own trays \((\d+) to (\d+)\)", five[0])[0]
    assert f"5 weighed trays are worth {worth} without it ({low} to {high})" in readme
    assert f"5 trays were worth {worth} (likely {low} to {high})" in page
    gap, near, far = re.findall(r"[+-](\d+\.\d)", next(line for line in five if "own trays only" in line))
    assert f"{gap} g closer than this kitchen's own trays alone ({near} to {far})" in readme
    off = f"{five_weighed('fpb-full'):.0f}"
    assert f"still {off} g off per tray" in readme and f"still {off} grams off per tray" in page
    held = next(line for line in third.splitlines() if "%" in line).split("|", 2)[2]
    assert f"| Third kitchen, full |{held}" in readme


def test_the_readme_table_on_choosing_trays_matches():
    readme = (ROOT / "README.md").read_text()
    rows = {"as they come": "Trays as they come", "fullest first": "Fullest first",
            "light to heavy": "A middle, a light, a heavy one, and so on",
            "most telling": "The one that should narrow the ranges most"}
    found = {}
    for name in PICKED:
        table = pd.read_csv(ROOT / "results" / f"{name}-picking.csv.gz").query("weighed == 5")
        sums = (table.error * table.trays).groupby(table.method).sum()
        found[name] = sums / table.groupby("method").trays.sum()
    for way, words in rows.items():
        assert f"| {words} | " + " | ".join(f"{found[k][way]:.0f}" for k in PICKED) + " |" in readme


def test_the_website_says_what_the_scores_say(rebuilt):
    page = " ".join((ROOT / "web" / "index.html").read_text().split())
    worth = re.findall(r"5 weighed are worth (\d+) of its own trays \((\d+) to (\d+)\)", rebuilt)[0]
    assert "weighing 5 trays was worth weighing {} without it (likely {} to {})".format(*worth) in page
    for label, method in (("This page's model", "both"), ("Only the kitchen's own trays", "own trays only"),
                          ("The same guess for every tray", "same guess")):
        cells = []
        for name in ("canteen-late", "lefood"):
            table = pd.read_csv(ROOT / "results" / f"{name}.csv.gz")
            part = table[(table.weighed == 5) & (table.method == method)]
            cells.append(f"<td>{np.average(part.error, weights=part.trays):.0f}</td>")
        assert f'<th scope="row">{label}</th> ' + " ".join(cells) in page
    assert f"nobody had eaten from, it was {five_weighed('canteen-late-full'):.0f} grams off with 5 weighed" in page


def five_weighed(name):
    part = pd.read_csv(ROOT / "results" / f"{name}.csv.gz").query("weighed == 5 and method == 'both'")
    return np.average(part.error, weights=part.trays)


def test_the_readme_compares_the_first_version_with_the_scores_of_this_one():
    readme = (ROOT / "README.md").read_text()
    for label, first, name in (("Canteen, leftovers", 34, "canteen-late"), ("Canteen, full trays", 86, "canteen-late-full"),
                               ("Indonesian dishes, leftovers", 26, "lefood"), ("Indonesian dishes, full", 51, "lefood-full")):
        assert f"| {label} | {first} | {five_weighed(name):.0f} |" in readme


def test_the_answers_the_website_is_checked_against_are_up_to_date(empty):
    assert script(empty, "expect.py").returncode == 0
    new, old = (json.loads((root / "tests" / "site" / "expected.json").read_text())
                for root in (empty, ROOT))
    assert len(new) == len(old) == 24
    for one, other in zip(new, old):
        assert one["next"] == other["next"] and one["weighed"] == other["weighed"]
        for key in ("photos", "grams", "spreads"):
            assert np.allclose(one[key], other[key], atol=1e-3)


def test_every_command_in_the_readme_is_one_the_scripts_accept():
    lines = re.findall(r"^uv run python scripts/(\S+)(.*)$", (ROOT / "README.md").read_text(), re.MULTILINE)
    assert {name for name, _ in lines} >= {"download.py", "train.py", "score.py", "build_site.py"}
    for name, rest in lines:
        assert name in SCRIPTS
        text = (ROOT / "scripts" / name).read_text()
        for option in re.findall(r"--[a-z-]+", rest.split("#")[0]):
            assert f'"{option}"' in text, f"{name} {option}"
