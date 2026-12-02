"""Generate publication-style figures from the verified formal result tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from summarize_formal_experiment import calibration, read_episodes


COLORS = dict(zip(("A0", "A1", "A2", "A3", "A4", "A5"),
                  ("#263746", "#7885a6", "#7e50a1", "#b35026", "#13827c", "#1960a8")))
MARKERS = dict(zip(COLORS, ("o", "v", "s", "^", "D", "P")))


def reliability(directory, protocol, episodes):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8), gridspec_kw={"height_ratios": (3, 1)},
                             layout="constrained")
    for index, scope in enumerate(("first", "issued")):
        top = axes[0, index]
        top.axline((0, 0), (1, 1), color="#9a9a9a", lw=1, linestyle="--",
                   label="Perfect calibration")
        top.set(xlim=(-.03, 1.03), ylim=(-.03, 1.03), xlabel="Mean forecast",
                ylabel="Observed event frequency", title="First step" if scope == "first" else "Executed prefix")
        bottom = axes[1, index]
        for arm in protocol["arms"]:
            data, bins = calibration([row for row in episodes if row["arm"] == arm], scope)
            points = [row for row in bins if row["n"]]
            top.plot([p["mean_forecast"] for p in points], [p["event_rate"] for p in points],
                     marker=MARKERS[arm], markersize=5, lw=1.25, color=COLORS[arm],
                     label=f"{arm}  Brier {data['brier']:.3f}")
            bottom.plot(range(len(bins)), [row["n"] for row in bins],
                        marker=MARKERS[arm], linewidth=1.0, color=COLORS[arm])
        for axis in (top, bottom):
            axis.grid(alpha=.17)
            axis.spines[["top", "right"]].set_visible(False)
        labels = [f"{b['lower']:.2f}–{b['upper']:.2f}" for b in bins]
        bottom.set(yscale="symlog", ylabel="Forecast count", xticks=range(len(bins)), xticklabels=labels)
        bottom.tick_params(axis="x", labelsize=8)
        top.legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("Pre-filter conflict risk calibration", fontsize=15, fontweight="bold")
    fig.savefig(directory / "calibration.png", dpi=200)
    plt.close(fig)


def tradeoffs(directory, protocol, episodes):
    figs, axes = plt.subplots(1, 3, figsize=(11.8, 4.1), layout="constrained")
    fields = (
        ("completed tasks / step", lambda d: d["throughput"]),
        ("interventions / episode", lambda d: d["safety_interventions"]),
        ("fraction of over-budget cycles", lambda d: np.mean([c["over_budget"] for c in d["cycles"]])),
    )
    for ax, (label, extract) in zip(axes, fields):
        for arm in protocol["arms"]:
            ys = [np.mean([extract(row) for row in episodes if row["fleet"] == fleet and row["arm"] == arm])
                  for fleet in protocol["fleets"]]
            ax.plot(protocol["fleets"], ys, marker=MARKERS[arm], label=arm, color=COLORS[arm], linewidth=1.5)
        ax.set(xlabel="Fleet size (UAVs)", ylabel=label, xticks=protocol["fleets"])
        ax.grid(alpha=.20)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="best", frameon=False, ncols=2, fontsize=8)
    figs.suptitle("Operational trade-offs by fleet size", fontsize=15, fontweight="bold")
    figs.savefig(directory / "tradeoffs.png", dpi=200)
    plt.close(figs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    protocol, episodes = read_episodes(args.directory)
    reliability(args.directory, protocol, episodes)
    tradeoffs(args.directory, protocol, episodes)


if __name__ == "__main__":
    main()
