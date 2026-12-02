"""Plot held-out paired throughput differences and continuous safety counts."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent
with (root / "paired_differences.csv").open(encoding="utf-8") as handle:
    pairs = [r for r in csv.DictReader(handle)
             if r["metric"] == "throughput" and r["reference"] == "RCSR" and r["arm"] == "DG"]
with (root / "summary.csv").open(encoding="utf-8") as handle:
    totals = {r["arm"]: r for r in csv.DictReader(handle) if r["fleet"] == "all"}

pairs = sorted(pairs, key=lambda r: (int(r["fleet"]) if r["fleet"] != "all" else 99,
                                    int(r["delay"]) if r["delay"] != "all" else 99))
fig, (ax, bar) = plt.subplots(1, 2, figsize=(12, 5.6), width_ratios=(1.4, 1), layout="constrained")
for y, row in enumerate(pairs):
    val, low, high = (float(row[x]) for x in ("delta", "ci_lower", "ci_upper"))
    ax.errorbar(val, y, xerr=[[val-low], [high-val]], fmt="o", capsize=3,
                color=("#155eaa" if row["fleet"] == "all" else "#426e70"), linewidth=1.4)
ax.set_yticks(range(len(pairs)), ["Overall" if r["fleet"] == "all" else
    f'{r["fleet"]} UAVs / delay {r["delay"]}' for r in pairs])
ax.invert_yaxis()
ax.axvline(0, color="#777777", linestyle="--", linewidth=1)
ax.set_xlabel("DG minus RCSR (tasks completed per step)")
ax.set_title("Paired throughput difference")
ax.grid(axis="x", alpha=.2)
labels = ("Pair contacts", "Near misses", "Building contacts")
fields = ("physical_pair_contacts", "physical_pair_near_misses", "physical_building_contacts")
x = np.arange(len(labels))
for i, (arm, color) in enumerate((("RCSR", "#677084"), ("DG", "#155eaa"))):
    row = totals[arm]
    values = [round(float(row[field]) * int(row["episodes"])) for field in fields]
    bars = bar.bar(x + (i - .5)*.36, values, width=.36, color=color, label=arm)
    bar.bar_label(bars, padding=3, fontsize=9)
bar.set_xticks(x, labels, rotation=15, ha="right")
bar.set_title("Events in continuous replay")
bar.set_ylabel("Event count")
bar.legend(frameon=False)
bar.margins(y=.12)
fig.suptitle("Held-out RCSR comparison | 30 paired seeds", fontweight="bold")
fig.savefig(root / "heldout-comparison.png", dpi=190)
