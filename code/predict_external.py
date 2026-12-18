"""Predict an external set (PASSION) with every fold checkpoint of the given run tags; saves per-image probabilities.
Runs on Kaggle (GPU or CPU). Checkpoints are found under /kaggle/input/**/runs/<tag>/fold*_best.pt (kernel sources).
  python predict_external.py --tags prop_mnv3 base_mnv3 --manifest <passion_manifest.csv> --root <dir with cache_passion/>
Output: ../runs/external/<tag>_passion_fold<k>.csv with p_main_*, p_sub_*, p_fine_* and the manifest columns.

PRE-SPECIFIED mapping (fixed 6 Dec 2026, before any external result was seen) of DermaCon-IN subclass indices
(config.SUB_CLASSES) to the three PASSION conditions; probabilities are summed within each group:
  fungal    = {0 Fungal, 16 Fungal+Bacterial, 17 Inflammatory+Fungal}
  parasitic = {6 Parasitic, 15 Parasitic+Bacterial}
  eczema    = {2 Eczema and Dermatitis, 11 Inflammatory+Bacterial}
"""
import argparse, glob, os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import timm
import config as C

PASSION_GROUPS = {"fungal": [0, 16, 17], "parasitic": [6, 15], "eczema": [2, 11]}
ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--manifest", default="auto")
ap.add_argument("--root", default="")
ap.add_argument("--ckpt_glob", default="/kaggle/input/**/runs/{tag}/fold*_best.pt")
ap.add_argument("--out", default="../runs/external")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--bs", type=int, default=64)
a = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
if a.manifest == "auto":   # Kaggle: locate the private PASSION dataset
    a.manifest = sorted(glob.glob("/kaggle/input/**/passion_manifest.csv", recursive=True))[0]
    a.root = os.path.dirname(a.manifest)
man = pd.read_csv(a.manifest)
if a.limit:
    man = man.head(a.limit)


class Net(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.f = timm.create_model(backbone, pretrained=False, num_classes=0, drop_rate=0.2)
        with torch.no_grad():
            d = self.f(torch.zeros(1, 3, 224, 224)).shape[1]
        self.main = torch.nn.Linear(d, len(C.MAIN_CLASSES))
        self.sub = torch.nn.Linear(d, len(C.SUB_CLASSES))
        self.fine = torch.nn.Linear(d, 25)

    def forward(self, x):
        h = self.f(x)
        return self.main(h), self.sub(h), self.fine(h)


for tag in a.tags:
    cks = sorted(glob.glob(a.ckpt_glob.format(tag=tag), recursive=True))
    print(tag, len(cks), "checkpoints", flush=True)
    for ck in cks:
        k = os.path.basename(ck)[4]
        st = torch.load(ck, map_location=DEV, weights_only=False)
        args = st["args"]
        net = Net(args["backbone"]).to(DEV).eval()
        net.load_state_dict(st["model"])
        tf = T.Compose([T.Resize(args["img"]), T.CenterCrop(args["img"]), T.ToTensor(),
                        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        outs = [[], [], []]
        with torch.no_grad():
            for i in range(0, len(man), a.bs):
                x = torch.stack([tf(Image.open(os.path.join(a.root, p)).convert("RGB")) for p in man.path.iloc[i:i + a.bs]]).to(DEV)
                with torch.autocast(DEV, enabled=DEV == "cuda"):
                    o1, o2 = net(x), net(torch.flip(x, dims=[3]))
                for j in range(3):
                    outs[j].append(((F.softmax(o1[j].float(), 1) + F.softmax(o2[j].float(), 1)) / 2).cpu().numpy())
        df = man.copy()
        for name, o in zip(("main", "sub", "fine"), outs):
            P = np.concatenate(o)
            for j in range(P.shape[1]):
                df[f"p_{name}_{j}"] = P[:, j]
        Ps = df[[f"p_sub_{j}" for j in range(len(C.SUB_CLASSES))]].values
        for g, idx in PASSION_GROUPS.items():
            df[f"g_{g}"] = Ps[:, idx].sum(1)
        df.to_csv(os.path.join(a.out, f"{tag}_passion_fold{k}.csv"), index=False)
        m3 = df[df.main3 == 1]
        G = m3[[f"g_{g}" for g in PASSION_GROUPS]].values.argmax(1)
        y = m3.group.map({g: i for i, g in enumerate(PASSION_GROUPS)}).values
        print(f"  fold {k}: 3-way acc {np.mean(G == y):.3f} (n={len(m3)})", flush=True)
