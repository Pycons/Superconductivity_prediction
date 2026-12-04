import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm
from periodictable import elements

NAME = "Kaplan"
DATASET_FILE = "data/dataset.pt"
N_WORST = 150
MIN_COUNT = 10
OUT_DIR = Path("plots/error_analysis") / NAME

def composition_string(x_row):
    idx = np.where(x_row[1:119] > 0)[0] + 1
    return "".join(f"{elements[z].symbol}{x_row[z] / 100:.3f}" for z in idx)


def table_position(z):
    if 57 <= z <= 71:
        return 8.4, z - 57 + 2
    if 89 <= z <= 103:
        return 9.4, z - 89 + 2
    if z <= 2:
        return 0, (0 if z == 1 else 17)
    for row, (first, last) in enumerate([(3, 10), (11, 18), (19, 36), (37, 54), (55, 86), (87, 118)], start=1):
        if first <= z <= last:
            i = z - first
            if row <= 2:
                return row, i if i < 2 else i + 10
            if row >= 5 and z > (56 if row == 5 else 88):
                i -= 14
            return row, i


def draw_ptable(values, norm, cmap, title, cbar_label, path, annotate=None):
    """values: array indexed by atomic number (NaN or None = element not shown, grey cell).
    annotate: function(value) -> small text under the symbol (or None)."""
    cmap = plt.get_cmap(cmap)
    fig, ax = plt.subplots(figsize=(18, 9))
    for z in range(1, 119):
        row, col = table_position(z)
        v = values[z]
        present = v is not None and np.isfinite(v)
        color = cmap(norm(v)) if present else "#eeeeee"
        if present:
            r, g, b = color[:3]
            text_color = "white" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"
        else:
            text_color = "#999999"
        ax.add_patch(plt.Rectangle((col, -row), 0.94, 0.94, color=color))
        ax.text(col + 0.47, -row + 0.55, elements[z].symbol, ha="center", va="center",
                fontsize=17, fontweight="bold", color=text_color)
        if present and annotate is not None:
            ax.text(col + 0.47, -row + 0.18, annotate(v), ha="center", va="center",
                    fontsize=8, color=text_color)
    ax.set_xlim(-0.2, 18.2)
    ax.set_ylim(-9.9, 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=22)
    cbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label(cbar_label, fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def ptable_plots(X_sel, X_ref, label, prefix):
    frac_sel = (X_sel > 0).mean(axis=0)
    frac_ref = (X_ref > 0).mean(axis=0)
    n = len(X_sel)

    vals = np.array([f if f > 0 else np.nan for f in frac_sel], dtype=float)
    pos = vals[np.isfinite(vals)]
    draw_ptable(vals, LogNorm(vmin=pos.min(), vmax=pos.max()), "viridis",
                f"Fraction of the {n} {label} containing each element",
                "Fraction of samples (log scale)", OUT_DIR / f"{prefix}_ptable.jpg",
                annotate=lambda v: f"{100 * v:.1f}%")

    count_ref = (X_ref > 0).sum(axis=0)
    enr = np.full(len(frac_sel), np.nan)
    for z in range(1, 119):
        if count_ref[z] >= MIN_COUNT and frac_sel[z] > 0:
            enr[z] = np.log2(frac_sel[z] / frac_ref[z])
    lim = max(1.0, np.nanmax(np.abs(enr)))
    draw_ptable(enr, TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim), "RdBu_r",
                f"Enrichment of elements among the {n} {label}\n"
                f"(log2 of fraction in selection / fraction in validation set; "
                f"elements with < {MIN_COUNT} validation samples not shown)",
                "log2 enrichment  (>0: over-represented)", OUT_DIR / f"{prefix}_enrichment.jpg",
                annotate=lambda v: f"{v:+.1f}")


def plot_confusion(y_true, y_pred, path):
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    rows = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n{100 * rows[i, j]:.1f}%", ha="center", va="center", fontsize=14,
                    color="white" if rows[i, j] > 0.5 else "black")
    ax.set_xticks([0, 1], ["non-SC", "SC"])
    ax.set_yticks([0, 1], ["non-SC", "SC"])
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Confusion matrix (validation, N = {cm.sum()})\npercentages: % of each true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_parity(tc_true, tc_pred, path):
    mae = np.abs(tc_pred - tc_true).mean()
    lim = max(tc_true.max(), tc_pred.max()) * 1.05
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(tc_true, tc_pred, s=10, alpha=0.35, edgecolor="none")
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    ax.set_xlim(0, lim)
    ax.set_ylim(min(0, tc_pred.min() * 1.05), lim)
    ax.set_aspect("equal")
    ax.set_xlabel("True Tc (K)")
    ax.set_ylabel("Predicted Tc (K)")
    ax.set_title(f"Validation superconductors (N = {len(tc_true)}), MAE = {mae:.2f} K")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_hist(groups, bins, title, path):
    """groups: list of (values, label, color), drawn stacked (counts)."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist([g[0] for g in groups], bins=bins, stacked=True, color=[g[2] for g in groups],
            label=[g[1] for g in groups], edgecolor="white")
    ax.set_xlabel("True critical temperature Tc (K)")
    ax.set_ylabel("Number of materials")
    ax.set_title(title, fontsize=11)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_csv(path, idx, X, tc_true, tc_pred, p_sc):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["val_index", "composition", "Tc_true", "Tc_pred", "P_SC"])
        for i in idx:
            w.writerow([i, composition_string(X[i]), f"{tc_true[i]:.2f}", f"{tc_pred[i]:.2f}", f"{p_sc[i]:.3f}"])

def plot_error_hist(err, path):
    """Histogram of (predicted - true) Tc for the true superconductors.
    Errors beyond the 99.5th percentile of |error| are put in the outer bins."""
    lim = np.percentile(np.abs(err), 99.5)
    bins = np.linspace(-lim, lim, 61)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(np.clip(err, -lim, lim), bins=bins, color="tab:blue", edgecolor="white")
    ax.axvline(0, color="k", lw=1)
    ax.set_xlabel("Predicted Tc - true Tc (K)")
    ax.set_ylabel("Number of materials")
    ax.set_title(f"Tc error, validation superconductors (N = {len(err)})\n"
                 f"MAE = {np.abs(err).mean():.2f} K, mean = {err.mean():+.2f} K "
                 f"(errors beyond +-{lim:.0f} K in the outer bins)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def analyse(X_val, tc_true, is_sc, tc_pred, p_sc, tc_max):
    """X_val (N,120); tc_true, tc_pred (N,); is_sc (N,) in {0,1}; p_sc (N,) = P(superconductor)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    y_pred = (p_sc > 0.5).astype(int)
    bins = np.linspace(0, tc_max, 60)              

    # 1) confusion matrix
    plot_confusion(is_sc, y_pred, OUT_DIR / "confusion_matrix.jpg")

    # 2) predicted vs true Tc (true superconductors)
    sc = is_sc == 1
    plot_parity(tc_true[sc], tc_pred[sc], OUT_DIR / "parity_tc.jpg")

    # 3) worst classified: wrong class, highest confidence in the (wrong) predicted class
    wrong = np.where(y_pred != is_sc)[0]
    conf = np.where(y_pred == 1, p_sc, 1 - p_sc)    # probability given to the predicted class
    worst_cls = wrong[np.argsort(-conf[wrong])][:N_WORST]
    fn = worst_cls[is_sc[worst_cls] == 1]            # true SC predicted non-SC
    fp = worst_cls[is_sc[worst_cls] == 0]            # true non-SC predicted SC (Tc = 0)
    plot_hist([(tc_true[fn], f"SC predicted non-SC ({len(fn)})", "tab:red")], bins,
              f"Tc of the {len(worst_cls)} worst classified (min. confidence {conf[worst_cls[-1]]:.2f})\n"
              f"+ {len(fp)} non-superconductors predicted SC (Tc = 0, not shown)",
              OUT_DIR / "worst_cls_hist.jpg")
    ptable_plots(X_val[worst_cls], X_val, "worst classified materials", "worst_cls")
    save_csv(OUT_DIR / "worst_cls.csv", worst_cls, X_val, tc_true, tc_pred, p_sc)

    # 4) worst regression: largest |Tc_pred - Tc_true|, among true superconductors
    sc_idx = np.where(sc)[0]
    err = tc_pred - tc_true
    worst_reg = sc_idx[np.argsort(-np.abs(err[sc_idx]))][:N_WORST]
    under = worst_reg[err[worst_reg] < 0]
    over = worst_reg[err[worst_reg] >= 0]
    plot_hist([(tc_true[under], f"underestimated ({len(under)})", "tab:blue"),
               (tc_true[over], f"overestimated ({len(over)})", "tab:red")], bins,
              f"Tc of the {len(worst_reg)} largest Tc errors "
              f"(|error| >= {np.abs(err[worst_reg[-1]]):.1f} K)",
              OUT_DIR / "worst_reg_hist.jpg")
    ptable_plots(X_val[worst_reg], X_val, "materials with the largest Tc error", "worst_reg")
    save_csv(OUT_DIR / "worst_reg.csv", worst_reg, X_val, tc_true, tc_pred, p_sc)

    plot_error_hist(tc_pred[sc] - tc_true[sc], OUT_DIR / "error_hist.jpg")

    print(f"wrong classifications: {len(wrong)} of {len(is_sc)}  "
          f"(false negatives {int(((y_pred == 0) & sc).sum())}, false positives {int(((y_pred == 1) & ~sc).sum())})")
    print("saved in", OUT_DIR)

if __name__ == "__main__":
    import torch
    from torch.utils.data import TensorDataset
    from make_model import TwoHeadNet

    d = torch.load(DATASET_FILE)
    val_ds = TensorDataset(d["x_val"], d["y_val"])
    net = TwoHeadNet.load(f"models/{NAME}.pt").double()
    tc_pred, probs, y = net.predict(val_ds)         # Tc (N,), class probs (N,2), labels (N,3)

    X_val = d["x_val"].reshape(-1, 120).numpy().astype(float)
    tc_max = float(max(d["y_train"][:, 2].max(), d["y_val"][:, 2].max()))
    analyse(X_val, y[:, 2].numpy(), y[:, 1].numpy().astype(int),
            tc_pred.numpy(), probs[:, 1].numpy(), tc_max)