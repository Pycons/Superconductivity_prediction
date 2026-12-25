"""Plots for the dataset built by make_dataset.py:
  1. histograms of the critical temperature (total / training / validation)
  2. fraction of materials containing each element (total / training / validation)

Run from the project folder:   python plot_dataset.py
Output: images in the plots/ folder
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from periodictable import elements
from matplotlib.ticker import MultipleLocator
from matplotlib.colors import LogNorm 

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
DATASET_FILE = "data/dataset.pt"
PLOTS_DIR = Path("plots/data_plots")
ONLY_SC_FOR_TC = True      # True: Tc histograms only for superconductors (False: include Tc = 0)
N_BINS = 60
COLORS = {"total": "tab:blue", "training": "tab:green", "validation": "tab:orange"}
CMAP = "viridis"
TOP_N = 25

PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------
# Load the data
# ----------------------------------------------------------------------------
d = torch.load(DATASET_FILE)

# x: (N, 1, 10, 12) -> (N, 120). Column index = atomic number, value = percentage of that element
X_train = d["x_train"].reshape(-1, 120).numpy()
X_val = d["x_val"].reshape(-1, 120).numpy()
tc_train = d["y_train"][:, 2].numpy()
tc_val = d["y_val"][:, 2].numpy()

datasets = {
    "total": (np.vstack([X_train, X_val]), np.concatenate([tc_train, tc_val])),
    "training": (X_train, tc_train),
    "validation": (X_val, tc_val),
}

# ----------------------------------------------------------------------------
# 1. Histograms of the critical temperature
# ----------------------------------------------------------------------------
tc_sets = {name: (tc[tc > 0] if ONLY_SC_FOR_TC else tc) for name, (_, tc) in datasets.items()}

bins = np.linspace(0, tc_sets["total"].max(), N_BINS)           # same bins for the three plots
ymax = max(np.histogram(tc, bins=bins, density=True)[0].max() for tc in tc_sets.values()) * 1.05

for name, tc in tc_sets.items():
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(tc, bins=bins, color=COLORS[name], edgecolor="white", density=True)
    ax.set_ylim(0, ymax)                                         # same y scale for the three plots
    ax.set_title(f"Critical temperature distribution - {name} (N = {len(tc)})")
    ax.set_xlabel("Critical temperature (K)")
    ax.set_ylabel("Fraction of samples")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"hist_tc_{name}.jpg", dpi=150)
    plt.close(fig)

# This second histogram is made to reproduce the one showed in the paper by Kaplan et al.

tc = np.concatenate([tc_train, tc_val])
BIN_WIDTH = 3                                               # K, estimated from the paper figure
bins = np.arange(0, tc.max() + BIN_WIDTH, BIN_WIDTH)
weights = np.ones(len(tc)) / len(tc)                        # each sample counts 1/N -> fraction per bin

fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(tc, bins=bins, weights=weights, color=COLORS["total"], edgecolor="white")
ax.axvline(tc.mean(), color="gray", ls="--", lw=1.2, label=f"mean = {tc.mean():.1f} K")
ax.set_title(f"Critical temperature distribution - total (N = {len(tc)})")
ax.set_xlabel("Critical temperature (K)")
ax.set_ylabel("Fraction of samples")
ax.legend()
fig.tight_layout()
fig.savefig(PLOTS_DIR / "hist_tc_total_paper.jpg", dpi=150)
plt.close(fig)

# Element content of the three sets (used by the plots below)
datasets = {"total": np.vstack([X_train, X_val]), "training": X_train, "validation": X_val}
fractions = {name: (X > 0).mean(axis=0) for name, X in datasets.items()}   # index = atomic number

# ----------------------------------------------------------------------------
# Position (row, column) of each element in the periodic table
# ----------------------------------------------------------------------------
def table_position(z):
    if 57 <= z <= 71:                       # lanthanides: separate row below the table
        return 8.4, z - 57 + 2
    if 89 <= z <= 103:                      # actinides
        return 9.4, z - 89 + 2
    if z <= 2:
        return 0, (0 if z == 1 else 17)
    for row, (first, last) in enumerate([(3, 10), (11, 18), (19, 36), (37, 54), (55, 86), (87, 118)], start=1):
        if first <= z <= last:
            i = z - first
            if row <= 2:                    # periods 2 and 3: 2 elements, gap, 6 elements
                return row, i if i < 2 else i + 10
            if row >= 5 and z > (56 if row == 5 else 88):   # skip the f-block
                i -= 14
            return row, i


# Same colour scale for the three sets, so the colours can be compared between plots
all_values = np.concatenate([f[1:119][f[1:119] > 0] for f in fractions.values()])
norm = LogNorm(vmin=all_values.min(), vmax=all_values.max())
cmap = plt.get_cmap(CMAP)

# ----------------------------------------------------------------------------
# 2. Periodic table heatmap
# ----------------------------------------------------------------------------
for name, frac in fractions.items():
    fig, ax = plt.subplots(figsize=(18, 9))
    for z in range(1, 119):
        row, col = table_position(z)
        f = frac[z]
        present = f > 0
        color = cmap(norm(f)) if present else "#eeeeee"
        text_color = ("white" if norm(f) < 0.6 else "black") if present else "#999999"
        ax.add_patch(plt.Rectangle((col, -row), 0.94, 0.94, color=color))
        ax.text(col + 0.47, -row + 0.55, elements[z].symbol, ha="center", va="center",
                fontsize=17, fontweight="bold", color=text_color)
        if present:
            ax.text(col + 0.47, -row + 0.18, f"{100 * f:.1f}%", ha="center", va="center",
                    fontsize=8, color=text_color)
    ax.set_xlim(-0.2, 18.2)
    ax.set_ylim(-9.9, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Element distribution - {name} (N = {len(datasets[name])})",
                 fontsize=22)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label("Fraction of samples", fontsize=14)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"ptable_{name}.jpg", dpi=110)
    plt.close(fig)

# ----------------------------------------------------------------------------
# 3. Horizontal bars of the most frequent elements
# ----------------------------------------------------------------------------
xmax = max(f[1:119].max() for f in fractions.values()) * 1.12      # same x range for the three plots
for name, frac in fractions.items():
    order = np.argsort(frac[1:119])[::-1][:TOP_N] + 1              # atomic numbers, most frequent first
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.barh(range(TOP_N), frac[order], color=COLORS[name])
    ax.set_yticks(range(TOP_N))
    ax.set_yticklabels([elements[int(z)].symbol for z in order], fontsize=18)
    ax.invert_yaxis()                                              # most frequent at the top
    ax.tick_params(axis="x", labelsize=16)
    for i, z in enumerate(order):
        ax.text(frac[z] + 0.005, i, f"{100 * frac[z]:.1f}%", va="center", fontsize=14)
    ax.set_xlim(0, xmax)
    ax.set_xlabel("Fraction of samples", fontsize=20)
    ax.set_title(f"Top {TOP_N} elements - {name} (N = {len(datasets[name])})", fontsize=24)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"top_elements_{name}.jpg", dpi=110)
    plt.close(fig)


print(f"Plots saved in {PLOTS_DIR}/")