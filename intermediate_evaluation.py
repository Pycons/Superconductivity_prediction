import json
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torch.utils.data import TensorDataset
from make_model import TwoHeadNet

# --- quali reti valutare: tutte le intermedie + eventuali riferimenti ---
NAMES = sorted(p.stem for p in Path("models").glob("intermediate_*.pt"))
NAMES += ["small_16", "big_Kaplan"]   # <- metti i tuoi nomi reali

d = torch.load("data/dataset.pt")
train_ds = TensorDataset(d["x_train"], d["y_train"])
val_ds = TensorDataset(d["x_val"], d["y_val"])
Path("plots/training").mkdir(parents=True, exist_ok=True)


def epoch_axis(hist):
    """Asse delle epoche cumulativo (utile per il two-stage) e confini tra stadi."""
    x, boundaries, offset, last, prev = [], [], 0, 0, hist["stage"][0]
    for st, ep in zip(hist["stage"], hist["epoch"]):
        if st != prev:
            offset += last
            boundaries.append(offset)
            prev = st
        x.append(ep + offset)
        last = ep
    return x, boundaries


def plot_training(name, hist):
    x, boundaries = epoch_axis(hist)
    panels = [("Train loss (per sample)", ["train_loss"]),
              ("Validation R$^2$", ["val_R2"]),
              ("Validation accuracy", ["val_acc", "val_acc_skill"]),
              ("(R$^2$ + corrected accuracy) / 2", ["val_overall"])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (title, keys) in zip(axes.flat, panels):
        for k in keys:
            ax.plot(x, hist[k], label=k)
        for b in boundaries:
            ax.axvline(b, color="gray", ls="--")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        if len(keys) > 1:
            ax.legend()
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(f"plots/training/{name}.jpg", dpi=150)
    plt.close(fig)                      # libera memoria nel ciclo


rows = []
for name in NAMES:
    if not Path(f"models/{name}.pt").exists():
        print("manca il modello:", name)
        continue
    net = TwoHeadNet.load(f"models/{name}.pt").double()
    hist = json.load(open(f"results/{name}_hist.json"))
    tr = net.scores(train_ds, train_ds)
    va = net.scores(val_ds, train_ds)

    print(f"\n=== {name} ===")
    print("parameters:", sum(p.numel() for p in net.parameters()))
    print(f"training time: {hist['time_s'][-1]:.1f} s")
    print("train", {k: round(v, 4) for k, v in tr.items()})
    print("val  ", {k: round(v, 4) for k, v in va.items()})

    plot_training(name, hist)
    rows.append((name, sum(p.numel() for p in net.parameters()), tr, va))

# --- tabella di confronto (validation) ---
print("\n| rete | parametri | R2 | MAE (K) | acc corr. | overall | acc corr. train |")
print("|---|---|---|---|---|---|---|")
for name, n, tr, va in rows:
    print(f"| {name} | {n} | {va['R2']:.3f} | {va['MAE_K']:.2f} | "
          f"{va['acc_skill']:.3f} | {va['overall']:.3f} | {tr['acc_skill']:.3f} |")

print("\n% LaTeX")
for name, n, tr, va in rows:
    tex_name = name.replace("_", r"\_")
    print(f"{tex_name} & {n:,} & {va['R2']:.3f} & {va['MAE_K']:.2f} & "
          f"{va['acc_skill']:.3f} & {va['overall']:.3f} & {tr['acc_skill']:.3f} \\\\")