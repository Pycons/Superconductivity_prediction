import json
from pathlib import Path
import torch
from torch.utils.data import TensorDataset
from make_model import TwoHeadNet

NAME = "big_Kaplan"
EPOCHS = 5000                      # per stage (just a test; the paper uses 5000)

d = torch.load("data/dataset.pt")
train_ds = TensorDataset(d["x_train"], d["y_train"])
val_ds = TensorDataset(d["x_val"], d["y_val"])

torch.manual_seed(0)
net = TwoHeadNet(backbone=(32, 32, 32), backbone_dropout=(0, 0, 0),
           cls_hidden=(64, 64, 64), cls_dropout=(0.25, 0.5, 0.25),
           reg_hidden=(64, 64, 128, 64, 512), reg_dropout=(0, 0, 0, 0.25, 0.5))
hist = net.train_joint(train_ds, val_ds, epochs=EPOCHS, lam=300)

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
net.save(f"models/{NAME}.pt")
json.dump(hist, open(f"results/{NAME}_hist.json", "w"))