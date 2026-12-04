from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


NAMES = ["big_Kaplan"]                       
DATASET_FILE = "data/dataset.pt"
OUT_DIR = Path("plots/phase_scan")
LSCO_TC_MAX = 38.0                           
Z = dict(La=57, Sr=38, Cu=29, O=8, Y=39, Ba=56)   


def vector(formula):
    v = np.zeros(120)
    for sym, amount in formula.items():
        v[Z[sym]] = amount
    return 100 * v / v.sum()


def lsco(x):
    return {"La": 2 - x, "Sr": x, "Cu": 1.0, "O": 4.0}


def ybco(delta):
    return {"Y": 1.0, "Ba": 2.0, "Cu": 3.0, "O": 7.0 - delta}



def family_points(X, tc, family):
    keep = {"lsco": ["La", "Sr", "Cu", "O"], "ybco": ["Y", "Ba", "Cu", "O"]}[family]
    allowed = np.zeros(120, dtype=bool)
    allowed[[Z[s] for s in keep]] = True
    allowed[0] = True
    only = ~((X > 0) & ~allowed).any(axis=1)    
    param, tcs, idx = [], [], []
    for i in np.where(only)[0]:
        f = {s: X[i, Z[s]] for s in keep}
        if family == "lsco":
            if f["La"] > 0 and f["Cu"] > 0 and f["O"] > 0 and abs((f["La"] + f["Sr"]) / f["Cu"] - 2) < 0.1:
                param.append(f["Sr"] / f["Cu"])
        else:
            if (f["Y"] > 0 and f["O"] > 0 and abs(f["Ba"] / f["Y"] - 2) < 0.1
                    and abs(f["Cu"] / f["Y"] - 3) < 0.15):
                d = 7 - f["O"] / f["Y"]
                if -0.2 <= d <= 1.2:
                    param.append(d)
                else:
                    continue
        if len(param) > len(tcs):
            tcs.append(tc[i])
            idx.append(i)
    return np.array(param), np.array(tcs), np.array(idx)


def read_reference(path):
    p = Path(path)
    if not p.exists():
        return None
    return np.loadtxt(p, delimiter=",", skiprows=1)



def make_plot(family, curves, pts, reference, path):
    title, xlabel, grid_xlim = {
        "lsco": ("La$_{2-x}$Sr$_x$CuO$_4$", "x (Sr content)", None),
        "ybco": ("YBa$_2$Cu$_3$O$_{7-\\delta}$", "$\\delta$ (oxygen deficiency)", None),
    }[family]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]})
    param, tcs, is_val = pts
    if len(param):
        for mask, marker, lab in [(~is_val, "o", "dataset (training)"), (is_val, "^", "dataset (validation)")]:
            ax1.scatter(param[mask], tcs[mask], marker=marker, s=22, alpha=0.5, color="gray", label=lab)
    for name, (g, tc_pred, p_sc) in curves.items():
        ax1.plot(g, tc_pred, lw=2, label=f"network: {name}")
        ax2.plot(g, p_sc, lw=2)
    if family == "lsco":
        g = np.linspace(0.05, 0.27, 100)
        ax1.plot(g, LSCO_TC_MAX * (1 - 82.6 * (g - 0.16) ** 2), "k--", lw=1.2,
                 label=f"empirical parabola, Tc,max = {LSCO_TC_MAX:.0f} K")
    if reference is not None:
        ax1.plot(reference[:, 0], reference[:, 1], "k-s", ms=4, lw=1, label="reference (from reference/ CSV)")
    ax1.set_ylabel("Tc (K)")
    ax1.set_title(f"Doping scan - {title}")
    ax1.legend(fontsize=8)
    ax1.set_ylim(bottom=min(-2, ax1.get_ylim()[0]))
    ax2.axhline(0.5, color="gray", ls=":")
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_ylabel("P(superconductor)")
    ax2.set_xlabel(xlabel)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(predict_fns, X_all, tc_all, is_val_all):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    grids = {"lsco": (np.linspace(0, 0.40, 161), lsco), "ybco": (np.linspace(0, 1.0, 101), ybco)}
    refs = {"lsco": read_reference("reference/lsco_tc_vs_x.csv"),
            "ybco": read_reference("reference/ybco_tc_vs_delta.csv")}
    for family, (grid, builder) in grids.items():
        V = np.stack([vector(builder(g)) for g in grid])
        curves = {name: (grid, *f(V)) for name, f in predict_fns.items()}
        param, tcs, idx = family_points(X_all, tc_all, family)
        print(f"{family}: {len(param)} dataset materials of this family")
        make_plot(family, curves, (param, tcs, is_val_all[idx] if len(idx) else np.zeros(0, bool)),
                  refs[family], OUT_DIR / f"{family}.jpg")
    print("saved in", OUT_DIR)


if __name__ == "__main__":
    import torch
    from make_model import TwoHeadNet

    d = torch.load(DATASET_FILE)
    X_all = np.vstack([d["x_train"].reshape(-1, 120).numpy(), d["x_val"].reshape(-1, 120).numpy()]).astype(float)
    tc_all = np.concatenate([d["y_train"][:, 2].numpy(), d["y_val"][:, 2].numpy()])
    is_val_all = np.concatenate([np.zeros(len(d["x_train"]), bool), np.ones(len(d["x_val"]), bool)])

    def make_predict(net):
        net.eval()
        def f(V):
            with torch.no_grad():
                tc, p = net(torch.tensor(V, dtype=torch.float64))
            return tc[:, 0].numpy(), p[:, 1].numpy()
        return f

    fns = {n: make_predict(TwoHeadNet.load(f"models/{n}.pt").double()) for n in NAMES}
    run(fns, X_all, tc_all, is_val_all)