"""Matplotlib settings for desk papers.

Calling use() before the first plot sets the Prometheus palette and the Geist font that the LaTeX class also uses. The
colours come from prometheuscapital.nl, so a chart looks the same in the paper and on the site.
"""
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
RED, BLUE, WARM, ROSE, SKY, WINE = "#70001E", "#002B8F", "#6B5E60", "#D9BFC2", "#125EE3", "#3E0212"
EVENT = "#991A23"
INK, GREY, LIGHT, PAPER = "#1C1416", "#756F6F", "#E4E0DE", "#FAF7F4"
# Brand red is the colour for a chart with one series. With two, brand red and navy are too dark to tell apart
# in the dataviz validator, so the pair is event red and the site blue, which pass on white. Warm grey is for
# context lines only, it has too little colour to be a series.
SERIES = [EVENT, SKY]


def use(fonts=HERE / "fonts"):
    for f in Path(fonts).glob("Geist-*.otf"):
        font_manager.fontManager.addfont(str(f))
    mpl.rcParams.update({
        "font.family": "Geist", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.prop_cycle": mpl.cycler(color=[RED]), "axes.edgecolor": GREY, "axes.labelcolor": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": LIGHT,
        "grid.linewidth": 0.6, "xtick.color": WARM, "ytick.color": WARM, "text.color": INK,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "lines.linewidth": 1.4, "pdf.fonttype": 42,
    })
