"""Turn the scores into the headline numbers and the chart in the README."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from score import RESULTS, curves

FIGURES = RESULTS.parent / "figures"
INK, SOFT, GRID = "#17241d", "#55635b", "#e4e9e5"
LINES = {  # method: (label, colour, dashes)
    "adapting": ("Practice in other halls and own trays", "#257de0", None),
    "one factor": ("Learned, then one correction factor", "#f47230", None),
    "own trays only": ("This hall's own trays only", "#00b894", None),
    "same guess": ("Same guess for every tray", "#8a988f", (4, 3)),
}


def worth(counts, errors, target):
    """How many weighed trays a method needs to reach an error, read off between the tested counts.
    Infinite if it never gets there."""
    errors = np.minimum.accumulate(errors)
    if errors[-1] > target:
        return np.inf
    i = int(np.argmax(errors <= target))
    if i == 0:
        return float(counts[0])
    share = (errors[i - 1] - target) / (errors[i - 1] - errors[i])
    low, high = np.log1p(counts[i - 1]), np.log1p(counts[i])
    return float(np.expm1(low + share * (high - low)))


class Results:
    """Errors by number of weighed trays, as measured and as they would be had other days been
    guessed: `again` holds `rounds` sets of whole days drawn with replacement. With many kitchens in
    the table, whole kitchens are drawn instead."""

    def __init__(self, table, rounds=2000):
        self.grid = curves(table)
        self.counts = self.grid.index.to_numpy()
        table = table.assign(sum=table.error * table.trays)
        many = "kitchen" in table and table.kitchen.nunique() > 1
        parts = [table.pivot_table(index="kitchen" if many else "day", columns=["method", "weighed"],
                                   values=value, aggfunc="sum")
                 for value in ("sum", "trays")]
        days = len(parts[0])
        times = np.random.default_rng(0).multinomial(days, np.full(days, 1 / days), rounds)
        top, bottom = (times @ part.fillna(0).to_numpy() for part in parts)
        self.again = {key: column for key, column in zip(parts[0].columns, (top / bottom).T)}

    def headline(self, best, weighed, rival="own trays only"):
        """Trays a hall would have to weigh on its own to match `weighed` trays with the model, with
        the range that 95% of the redrawn sets of days fall in."""
        rows = np.stack([self.again[rival, k] for k in self.counts], axis=1)
        found = [worth(self.counts, row, target) for row, target in zip(rows, self.again[best, weighed])]
        value = worth(self.counts, self.grid[rival].to_numpy(), self.grid[best][weighed])
        return value, *np.percentile(found, [2.5, 97.5], method="nearest")

    def gap(self, best, rival, weighed):
        """Grams per tray that `best` is closer than `rival`, with its 95% range."""
        found = self.again[rival, weighed] - self.again[best, weighed]
        value = self.grid[rival][weighed] - self.grid[best][weighed]
        return value, *np.percentile(found, [2.5, 97.5])


def draw_chart(tables, best):
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": ["Avenir Next", "DejaVu Sans"], "font.size": 11, "font.sans-serif": ["Arial"]})
    figure, axes = plt.subplots(1, len(tables), figsize=(5.2 * len(tables), 4.3), squeeze=False)
    for axis, (title, table) in zip(axes[0], tables.items()):
        grid = curves(table).rename(columns={best: "adapting"})
        x = np.log1p(grid.index)
        for name, (label, colour, dashes) in LINES.items():
            axis.plot(x, grid[name], color=colour, lw=2, marker="o", ms=5, label=label,
                      dashes=dashes or (None, None), mec="white", mew=0.8)
        axis.set_xticks(x, grid.index)
        axis.set_ylim(0)
        axis.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold")
        axis.set_xlabel("Trays weighed", color=SOFT)
        axis.grid(axis="y", color=GRID)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, colors=SOFT)
        axis.spines[:].set_visible(False)
    axes[0][0].set_ylabel("Grams off per tray", color=SOFT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncols=2, frameon=False, labelcolor=INK)
    figure.tight_layout(rect=(0, 0.13, 1, 1))
    figure.savefig(FIGURES / "trays-weighed.png", dpi=160, facecolor="white")


SHOWN = (0, 1, 3, 5, 12, 20, 50)
NAMES = {"same guess": "Same guess", "no weighing": "No weighing", "one factor": "One factor",
         "fine-tuned": "Fine-tuned", "own trays only": "Own trays only",
         "outlined by hand": "Outlined by hand", "closed": "Practice only", "reader": "Transformer",
         "both": "**Practice and own trays**"}


def as_markdown(table, value="error", form="{:.0f}", methods=NAMES):
    grid = curves(table, value)
    grid = grid[grid.index.isin(SHOWN)]
    lines = ["| Trays weighed | " + " | ".join(str(k) for k in grid.index) + " |",
             "|---" * (len(grid) + 1) + "|"]
    for name in methods:
        if name in grid:
            lines.append(f"| {NAMES[name]} | " + " | ".join(form.format(v) for v in grid[name]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("best", choices=["both", "closed", "reader"])
    parser.add_argument("kitchens", nargs="+")
    parser.add_argument("--chart", nargs="*", default=[], help="name=title of each panel")
    options = parser.parse_args()
    charts = dict(part.partition("=")[::2] for part in options.chart)
    for name in [*options.kitchens, *charts]:
        if not (RESULTS / f"{name}.csv.gz").exists():
            parser.error(f"no scores for {name} in results/, scripts/score.py makes them")
    tables = {name: pd.read_csv(RESULTS / f"{name}.csv.gz") for name in [*options.kitchens, *charts]}
    for name, table in tables.items():
        if options.best not in set(table.method):
            parser.error(f"{options.best} was not scored in {name}")
    for name in options.kitchens:
        table = tables[name]
        print(f"\n## {name}\n\n{as_markdown(table)}\n")
        print(as_markdown(table, "inside", "{:.0%}", [options.best]))
        results = Results(table)
        for weighed in results.counts[np.isin(results.counts, SHOWN)]:
            value, low, high = results.headline(options.best, weighed)
            print(f"\n{weighed} weighed are worth {value:.0f} of its own trays ({low:.0f} to {high:.0f})")
            for rival in ("closed", "one factor", "fine-tuned", "own trays only", "outlined by hand"):
                if rival != options.best and rival in set(table.method):
                    value, low, high = results.gap(options.best, rival, weighed)
                    print(f"  {value:+6.1f} g closer than {NAMES[rival].lower()} ({low:+.1f} to {high:+.1f})")
    if charts:
        draw_chart({title or name: tables[name] for name, title in charts.items()}, options.best)


if __name__ == "__main__":
    main()
