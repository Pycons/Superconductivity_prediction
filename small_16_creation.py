import json
from pathlib import Path
import torch
from torch.utils.data import TensorDataset
from make_model import TwoHeadNet

NAME = "small_16"
EPOCHS = 5000                      # per stage (just a test; the paper uses 5000)

d = torch.load("data/dataset.pt")
train_ds = TensorDataset(d["x_train"], d["y_train"])
val_ds = TensorDataset(d["x_val"], d["y_val"])

torch.manual_seed(0)
net = TwoHeadNet()
hist = net.train_joint(train_ds, val_ds, epochs=EPOCHS, lam=10000)
#hist = net.train_two_stage(train_ds, val_ds, epochs_reg=EPOCHS, epochs_cls=EPOCHS)

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
net.save(f"models/{NAME}.pt")
json.dump(hist, open(f"results/{NAME}_hist.json", "w"))