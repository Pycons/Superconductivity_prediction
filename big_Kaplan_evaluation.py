import json
from pathlib import Path
import matplotlib.pyplot as plt
import torch
from torch.utils.data import TensorDataset
from make_model import TwoHeadNet

NAME = "big_Kaplan"

d = torch.load("data/dataset.pt")
train_ds = TensorDataset(d["x_train"], d["y_train"])
val_ds = TensorDataset(d["x_val"], d["y_val"])

net = TwoHeadNet.load(f"models/{NAME}.pt").double()     # .double(): same precision as in training
hist = json.load(open(f"results/{NAME}_hist.json"))

print("parameters:", net.n_params)
print(f"training time: {hist['time_s'][-1]:.1f} s")
for label, ds in [("train", train_ds), ("val", val_ds)]:
    print(label, {k: round(v, 4) for k, v in net.scores(ds, train_ds).items()})

# epoch axis: stage 2 continues after stage 1
x, boundaries, offset, last, prev = [], [], 0, 0, hist["stage"][0]
for st, ep in zip(hist["stage"], hist["epoch"]):
    if st != prev:
        offset += last
        boundaries.append(offset)
        prev = st
    x.append(ep + offset)
    last = ep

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
fig.tight_layout()
Path("plots/training").mkdir(parents=True, exist_ok=True)
fig.savefig(f"plots/training/{NAME}.jpg", dpi=150)