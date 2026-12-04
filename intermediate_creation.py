import json
from pathlib import Path
import torch
from torch.utils.data import TensorDataset
from make_model import TwoHeadNet

EPOCHS = 5000
LAM = 300
SEEDS = [0]                      # es. [0, 1, 2] per avere una barra d'errore
LR_DROP = int(0.6 * EPOCHS)      # lr da 1e-4 a 1e-5 al 60% delle epoche

# --- strutture (stesse di small_16 e big_Kaplan) ---
SMALL = dict(backbone=(16,),         backbone_dropout=(0,),
             cls_hidden=(16,),       cls_dropout=(0,),
             reg_hidden=(16,),       reg_dropout=(0,))
BIG_BACKBONE = dict(backbone=(32, 32, 32), backbone_dropout=(0, 0, 0))
BIG_CLS = dict(cls_hidden=(64, 64, 64), cls_dropout=(0.25, 0.5, 0.25))
BIG_REG = dict(reg_hidden=(64, 64, 128, 64, 512),
               reg_dropout=(0, 0, 0, 0.25, 0.5))

CONFIGS = {
    "intermediate_backbone": {**SMALL, **BIG_BACKBONE},
    "intermediate_cls":      {**SMALL, **BIG_CLS},
    "intermediate_reg":      {**SMALL, **BIG_REG},
    # "small_16":   SMALL,                                   # già fatte,
    # "big_Kaplan": {**SMALL, **BIG_BACKBONE, **BIG_CLS, **BIG_REG},  # solo per rifarle
}

d = torch.load("data/dataset.pt")
train_ds = TensorDataset(d["x_train"], d["y_train"])
val_ds = TensorDataset(d["x_val"], d["y_val"])

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
summary_path = Path("results/ablation_summary.json")
summary = json.load(open(summary_path)) if summary_path.exists() else {}

for cfg_name, cfg in CONFIGS.items():
    for seed in SEEDS:
        name = f"{cfg_name}_lam{LAM}_ep{EPOCHS}_s{seed}"
        if Path(f"models/{name}.pt").exists():          # già fatta: salta
            print("skip", name)
            continue

        torch.manual_seed(seed)
        net = TwoHeadNet(**cfg)
        print(f"\n=== {name} ===")
        hist = net.train_joint(train_ds, val_ds, epochs=EPOCHS, lam=LAM,
                               lr_drop_epoch=LR_DROP)

        net.save(f"models/{name}.pt")
        json.dump(hist, open(f"results/{name}_hist.json", "w"))

        net = net.double()
        summary[name] = {
            "n_params": sum(p.numel() for p in net.parameters()),
            "time_s": hist["time_s"][-1],
            "train": net.scores(train_ds, train_ds),
            "val": net.scores(val_ds, train_ds),
        }
        json.dump(summary, open(summary_path, "w"), indent=2)   # salva dopo ogni rete