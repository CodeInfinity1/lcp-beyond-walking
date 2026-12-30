"""Draw the figures of the research note from the tables in results/.

    python -m smoothkick.plot results --out docs
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, PercentFormatter

INK, QUIET, GRID, GRAY = "#191919", "#666666", "#e7e7e7", "#9c9c9c"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# One name and color per method, the same in every figure.
STYLE = {
    "scaled": ("scaled (this project)", BLUE),
    "lcp": ("LCP (the paper)", ORANGE),
    "temporal": ("temporal", AQUA),
    "local": ("L2C2, simplified", GRAY),
    "masked": ("LCP, inputs freed by hand", GRAY),
    "filter": ("low-pass filter", GRAY),
    "reward": ("reward for small changes", GRAY),
    "none": ("no penalty", GRAY),
    "released": ("released kicker", GRAY),
}
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 9, "text.color": INK,
    "axes.edgecolor": "#c2c2c2", "axes.labelcolor": QUIET, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 10, "axes.titleweight": "semibold",
    "xtick.color": QUIET, "ytick.color": QUIET, "xtick.major.size": 0, "ytick.major.size": 0,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 200,
})


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def inputs(rows, path):
    rows = sorted(rows, key=lambda r: float(r["share_of_penalty"])
                  - float(r["share_of_action_change"]))
    fig, ax = plt.subplots(figsize=(6.6, 4.4), layout="constrained")
    for offset, column, color, name in (
            (0.19, "share_of_penalty", ORANGE, "share of the paper's penalty"),
            (-0.19, "share_of_action_change", BLUE, "share of the change of the action")):
        ax.barh([i + offset for i in range(len(rows))], [float(r[column]) for r in rows],
                height=0.34, color=color, label=name)
    ax.set_yticks(range(len(rows)), [r["inputs"] for r in rows], color=INK)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="x")
    ax.spines["bottom"].set_visible(False)
    ax.legend(loc="center right")
    fig.savefig(path)
    plt.close(fig)


def tradeoff(rows, path):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.0), layout="constrained", sharex=True)
    for ax, column, title in ((axes[0], "goals", "Goals against the keeper"),
                              (axes[1], "within_half_metre", "Shots within 0.5 m of the aim")):
        for method in reversed(STYLE):  # the main methods on top
            name, color = STYLE[method]
            points = sorted((float(r["action_jitter"]), float(r[column]))
                            for r in rows if r["method"] == method)
            if not points:
                continue
            x, y = zip(*points, strict=True)
            main = color != GRAY
            ax.plot(x, y, color=color, lw=2 if main else 1.2, marker="o", ms=8 if main else 6,
                    mec="white", mew=1.5, solid_capstyle="round", zorder=3 if main else 2,
                    label=name if main else None)
            if not main:
                ax.annotate(name, points[-1], xytext=(7, -3), textcoords="offset points",
                            color=QUIET, fontsize=7.5)
        ax.set_title(title)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([500, 1000, 2000, 5000, 10000, 20000]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel("Jitter of the action (rad/s³), less is smoother")
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_ylim(0, 1.03)
        ax.grid(axis="y")
    axes[1].legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def responses(rows, pair, path):
    """What is left of the reaction to each group of inputs, compared with the released kicker."""
    table = {}
    for row in rows:
        table.setdefault(row["run"], {})[row["inputs"]] = float(row["response"])
    groups = list(table["released"])
    kept = {run: {g: table[run][g] / table["released"][g] for g in groups} for run in pair}
    groups.sort(key=lambda g: kept[pair[1]][g] - kept[pair[0]][g])
    fig, ax = plt.subplots(figsize=(6.6, 4.0), layout="constrained")
    for i, group in enumerate(groups):
        ax.plot([kept[run][group] for run in pair], [i, i], color="#c2c2c2", lw=1.5, zorder=1)
    for run, color in zip(pair, (ORANGE, BLUE), strict=True):
        ax.scatter([kept[run][g] for g in groups], range(len(groups)), s=70, color=color,
                   edgecolor="white", linewidth=1.5, zorder=2,
                   label=STYLE.get(run.split("_")[0], (run,))[0])
    ax.set_yticks(range(len(groups)), groups, color=INK)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlim(left=0)
    ax.set_xlabel("Reaction of the action to this input, released kicker = 100%")
    ax.grid(axis="x")
    ax.legend(loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results")
    parser.add_argument("--out", default="docs")
    parser.add_argument("--pair", nargs=2, default=["lcp_0.002_s0", "scaled_0.01_s0"],
                        help="two runs with about the same jitter, the paper's first")
    args = parser.parse_args(argv)
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    inputs(read(results / "inputs.csv"), out / "inputs.png")
    tradeoff(read(results / "results.csv"), out / "tradeoff.png")
    responses(read(results / "responses.csv"), args.pair, out / "responses.png")


if __name__ == "__main__":
    main()
