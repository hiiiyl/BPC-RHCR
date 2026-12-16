"""Draw the six-planner comparison at manuscript width, using validated means only."""
from pathlib import Path
import csv,sys
BASE=Path(__file__).resolve().parent

import plot_style as sty
import numpy as np
from matplotlib.patches import Patch
def build():
    with (BASE/"results/main/means.csv").open() as f:rows=list(csv.DictReader(f))
    data={(r["panel"],r["arm"]):r for r in rows}
    arms=["SP-Gated","RCSR","CC-RHCR","RHCR-adapted","PIBT-adapted","BaF-guided"]
    labels=["BPC-RHCR","RCSR-RHCR","CC-RHCR","RHCR-adapted","PIBT-adapted","BaF-guided RHCR"]
    fig,axs=sty.plt.subplots(2,2,figsize=(sty.WIDTH,3.96),sharey=True)
    fig.subplots_adjust(left=.202,right=.976,bottom=.12,top=.83,hspace=.72,wspace=.25)
    for ax,metric,title,unit in zip(axs.flat,["throughput","unsafe_percent","contacts","near"],
        ["(a) Throughput","(b) Unsafe execution","(c) Pair contacts","(d) Closed near misses"],
        ["Tasks per step","Percent of fleet steps","Per 1,000 fleet steps","Per 1,000 fleet steps"]):
        sty.axes(ax,"x");ax.set_axisbelow(True)
        
        for name,h,off,fill,edge in [("main-short",120,.18,sty.LIGHT,sty.SLATE),("main-long",1000,-.18,sty.BLUE,sty.BLUE)]:
            vals=[float(data[name,a][metric]) for a in arms]
            if metric in ("contacts","near"):vals=[v*1000/h for v in vals]
            ax.barh(np.arange(5,-1,-1)+off,vals,height=.29,color=fill,edgecolor=edge,lw=.45)
        ax.set(yticks=range(5,-1,-1),yticklabels=labels,xlabel=unit,xlim=(0,ax.get_xlim()[1]),ylim=(-.5,5.5))
        ax.tick_params(axis="y",length=0);ax.set_title(title,loc="left")
    fig.legend([Patch(fc=sty.LIGHT,ec=sty.SLATE),Patch(fc=sty.BLUE,ec=sty.BLUE)],
               ["120 steps · 90 paired seed clusters","1,000 steps · 30 paired seed clusters"],loc="upper center",ncol=2,frameon=False)
    fig.savefig(BASE/"results/fig3.pdf",dpi=320)
    sty.plt.close(fig)

from collections import defaultdict
from statistics import mean
from matplotlib.colors import LinearSegmentedColormap
import plot_style as st
ARMS = ["SP-Gated", "RCSR", "CC-RHCR", "RHCR-adapted", "PIBT-adapted", "BaF-guided"]
LABELS = ["BPC-RHCR", "RCSR-RHCR", "CC-RHCR", "RHCR-adapted", "PIBT-adapted", "BaF-guided RHCR"]


def records(name):
    with (BASE / name).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def conditions():
    cells = defaultdict(dict)
    for row in records("results/main/episodes.csv"):
        if row["panel"] == "main-long":
            group = cells[row["arm"], int(row["fleet"]), int(row["delay"])]
            assert row["seed"] not in group and int(row["steps"]) == 1000
            group[row["seed"]] = row
    assert len(cells) == 54 and all(len(g) == 30 for g in cells.values())
    fig, axes = st.plt.subplots(2, 1, figsize=(6.26, 3.95))
    fig.subplots_adjust(left=.205, right=.98, top=.82, bottom=.105, hspace=.57)
    for ax, metric, title, colors in zip(axes, ["throughput", "unsafe_percent"],
            ["(a) Grid tasks per step", "(b) Unsafe fleet steps (%)"],
            [("#f3f7fa", "#84b2cd"), ("#fcf5ef", "#e8a596")]):
        v = np.array([[mean(float(r[metric]) for r in cells[a,n,d].values())
                       for n in (6,12,18) for d in (2,4,6)] for a in ARMS])
        ax.imshow(v, cmap=LinearSegmentedColormap.from_list(metric, colors), aspect="auto", vmin=0)
        ax.set_yticks(range(6), LABELS)
        ax.set_xticks(range(9), [2,4,6]*3)
        ax.tick_params(length=0, pad=2)
        ax.set_title(title, loc="left", pad=4)
        for i in (2.5,5.5):
            ax.axvline(i, color="white", lw=2.8)
        for (i,j), entry in np.ndenumerate(v):
            ax.text(j,i,f"{entry:.2f}",ha="center",va="center",fontsize=6.8,
                    color="black")
        for s in ax.spines.values(): s.set_visible(False)
    for x,n in zip((1,4,7),(6,12,18)):
        axes[0].text((x+.5)/9,1.38,f"{n} UAVs",transform=axes[0].transAxes,
                     ha="center",fontsize=8,weight="bold")
    axes[1].set_xlabel("Feedback delay (steps)")
    fig.savefig(BASE/"results/fig4.pdf",dpi=320)
    st.plt.close(fig)



if __name__=="__main__":
    build()
    conditions()
