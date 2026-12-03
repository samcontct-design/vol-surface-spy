"""Style des graphiques.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLEU, ORANGE, VERT = "#257de0", "#f47230", "#00b894"
ENCRE, ENCRE_2, GRILLE, AXE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": AXE, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRILLE, "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "text.color": ENCRE, "axes.labelcolor": ENCRE_2, "axes.titlecolor": ENCRE,
    "xtick.color": ENCRE_2, "ytick.color": ENCRE_2,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 9.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 9,
    "lines.linewidth": 2, "savefig.dpi": 160, "savefig.bbox": "tight",
})
