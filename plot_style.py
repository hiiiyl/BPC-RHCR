"""Shared journal plotting style and vector export utilities."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
BLUE, LIGHT, WASH = "#214f70", "#a9cbdc", "#eaf2f6"
RUST, SLATE, INK = "#b64e49", "#506e82", "#202a30"
CORAL = "#e9a39a"
WIDTH = 6.26
plt.rcParams.update({
    "font.family":"Times New Roman", "font.size":8, "axes.labelsize":7.5,
    "axes.titlesize":8.5, "axes.titleweight":"bold","axes.titlecolor":INK,
    "axes.labelcolor":INK,"text.color":INK,"xtick.color":"#39484b","ytick.color":"#39484b",
    "xtick.labelsize":7.6,"ytick.labelsize":7.6,"axes.linewidth":.6,"svg.fonttype":"path",
    "svg.hashsalt":"bpc-final-visuals","pdf.fonttype":42,
})

def axes(ax,grid="y"):
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#53616a")
    ax.tick_params(length=2.4,width=.55,pad=2)
    ax.set_axisbelow(True)
    ax.grid(axis=grid,color="#e5e9ec",lw=.42)

plt.rcParams.update({k:"black" for k in ["axes.titlecolor","axes.labelcolor","text.color","xtick.color","ytick.color"]})
