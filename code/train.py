"""Train one backbone on DermaCon-IN folds and save validation + official-test predictions.

Heads: main (8), sub (19), fine (24 diseases + 'other' = 25). Options:
  --heads main        flat main-class baseline (comparable to the published benchmark)
  --heads all         three heads (proposed)
  --la_tau T          logit-adjusted loss (Menon et al., ICLR 2021); 0 = plain cross-entropy
  --lambda_h L        hierarchy consistency: KL(main head || main marginal of sub head)
Outputs (in --out/<tag>/): fold<k>_best.pt, preds_fold<k>_{val,test}.csv, log_fold<k>.json
"""
import argparse, json, math, os, random, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import timm
import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", default="mobilenetv3_large_100.ra_in1k")
ap.add_argument("--folds", nargs="+", type=int, default=[0])
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--wd", type=float, default=0.05)
ap.add_argument("--img", type=int, default=C.IMG_SIZE)
ap.add_argument("--heads", choices=["main", "all"], default="all")
ap.add_argument("--la_tau", type=float, default=1.0)
ap.add_argument("--lambda_h", type=float, default=0.5)
# post hoc comparators added 18 Dec 2026 (main head): 'sampler' = class-balanced WeightedRandomSampler with weights
# 1/n_c, as in the DermaCon-IN authors' train_swin_mc.py; 'cw' = cross-entropy weighted by N/(K n_c). Default 'none'
# leaves every earlier run unchanged.
ap.add_argument("--imb", choices=["none", "sampler", "cw"], default="none")
ap.add_argument("--seed", type=int, default=C.SEED)
ap.add_argument("--tag", required=True)
ap.add_argument("--manifest", default="../manifest.csv")
ap.add_argument("--root", default="..", help="folder that contains cache/")
ap.add_argument("--out", default="../runs")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--smoke", action="store_true", help="2 epochs on 256 images")
a = ap.parse_args()

NF = 25  # 24 fine diseases + other
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DEADLINE = float(os.environ.get("TD_DEADLINE", "inf"))


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


man = pd.read_csv(a.manifest, dtype={"fst": str, "mst": str}).fillna({"exclude": "", "regions": ""})
man["fine_t"] = man["fine_idx"].where(man["fine_idx"] >= 0, NF - 1)
_fm = pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen_manifest.csv"))   # full label table
SUB2MAIN = _fm.groupby("sub_idx")["main_idx"].agg(lambda s: s.mode()[0]).reindex(range(len(C.SUB_CLASSES))).values.astype(np.int64)
M = torch.zeros(len(C.SUB_CLASSES), len(C.MAIN_CLASSES))
M[torch.arange(len(C.SUB_CLASSES)), torch.as_tensor(SUB2MAIN)] = 1.0
mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
tf_train = T.Compose([T.RandomResizedCrop(a.img, scale=(0.35, 1.0)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                      T.RandomRotation(20), T.ColorJitter(0.2, 0.2, 0.1, 0.0),   # no hue jitter: keeps skin tone
                      T.ToTensor(), T.Normalize(mean, std)])
tf_test = T.Compose([T.Resize(a.img), T.CenterCrop(a.img), T.ToTensor(), T.Normalize(mean, std)])


class DS(Dataset):
    def __init__(self, df, tf):
        self.df, self.tf = df.reset_index(drop=True), tf
    def __len__(self):
        return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = self.tf(Image.open(os.path.join(a.root, r.path)).convert("RGB"))
        return x, int(r.main_idx), int(r.sub_idx), int(r.fine_t), i


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = timm.create_model(a.backbone, pretrained=True, num_classes=0, drop_rate=0.2)
        # true feature width (e.g. MobileNetV3 head conv gives 1280, not num_features). Probe in eval mode
        # (fix 13 Dec 2026): MobileNetV4 has a BatchNorm after pooling, which cannot run a 1-image batch in train
        # mode. Runs before this fix (mnv3) did the probe in train mode: one BN running-stat update at init,
        # overwritten by the EMA over thousands of training steps, so their results are unaffected.
        self.f.eval()
        with torch.no_grad():
            d = self.f(torch.zeros(1, 3, 224, 224)).shape[1]
        self.f.train()
        self.main = nn.Linear(d, len(C.MAIN_CLASSES))
        self.sub = nn.Linear(d, len(C.SUB_CLASSES))
        self.fine = nn.Linear(d, NF)
    def forward(self, x):
        h = self.f(x)
        return self.main(h), self.sub(h), self.fine(h)


def log_prior(labels, k):
    c = np.bincount(labels, minlength=k).astype(np.float64) + 1.0
    return torch.tensor(np.log(c / c.sum()), dtype=torch.float32, device=DEV)


def bacc(y, p, k):
    rec = [np.mean(p[y == c] == c) for c in range(k) if np.any(y == c)]
    return float(np.mean(rec)) if rec else float("nan")


@torch.no_grad()
def predict(model, df):
    model.eval()
    dl = DataLoader(DS(df, tf_test), batch_size=64, shuffle=False, num_workers=a.workers)
    outs = [[], [], []]
    for x, *_ in dl:
        x = x.to(DEV)
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            o1 = model(x); o2 = model(torch.flip(x, dims=[3]))     # horizontal-flip TTA
        for j in range(3):
            outs[j].append(((F.softmax(o1[j].float(), 1) + F.softmax(o2[j].float(), 1)) / 2).cpu().numpy())
    return [np.concatenate(o) for o in outs]


def save_preds(df, probs, path):
    out = df[["image", "subject", "split", "fold", "main_idx", "sub_idx", "fine_idx", "fst", "mst", "sex", "age",
              "regions", "lesion_group"]].reset_index(drop=True).copy()
    for name, p in zip(("main", "sub", "fine"), probs):
        for j in range(p.shape[1]):
            out[f"p_{name}_{j}"] = p[:, j]
    out.to_csv(path, index=False)


def run_fold(k):
    seed_all(a.seed + k)
    tr = man[(man.split == "train") & (man.fold != k) & (man.exclude == "")]
    va = man[(man.split == "train") & (man.fold == k)]
    te = man[man.split == "test"]
    if a.smoke:
        tr, va, te = tr.sample(256, random_state=0), va.head(64), te.head(64)
    lp = [log_prior(tr.main_idx.values, len(C.MAIN_CLASSES)), log_prior(tr.sub_idx.values, len(C.SUB_CLASSES)),
          log_prior(tr.fine_t.values, NF)]
    model = Net().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    epochs = 2 if a.smoke else a.epochs
    cnt = np.bincount(tr.main_idx.values, minlength=len(C.MAIN_CLASSES)).astype(np.float64)
    cw_main = None
    if a.imb == "cw":
        cw_main = torch.tensor(cnt.sum() / (len(cnt) * np.maximum(cnt, 1.0)), dtype=torch.float32, device=DEV)
    if a.imb == "sampler":
        w = 1.0 / cnt[tr.main_idx.values]
        smp = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(tr), replacement=True,
                                                     generator=torch.Generator().manual_seed(a.seed + k))
        dl = DataLoader(DS(tr, tf_train), batch_size=a.bs, sampler=smp, num_workers=a.workers, drop_last=True,
                        pin_memory=True, persistent_workers=a.workers > 0)
    else:
        dl = DataLoader(DS(tr, tf_train), batch_size=a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                        pin_memory=True, persistent_workers=a.workers > 0)
    steps, warm = epochs * len(dl), len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler(enabled=DEV == "cuda")
    Md = M.to(DEV)
    best, hist, odir = -1.0, [], os.path.join(a.out, a.tag)
    os.makedirs(odir, exist_ok=True)
    for ep in range(epochs):
        if time.time() > DEADLINE - 1200:
            print("deadline: stopping early", flush=True); break
        model.train(); t0 = time.time(); tot = 0.0
        for x, ym, ys, yf, _ in dl:
            x, ym, ys, yf = x.to(DEV), ym.to(DEV), ys.to(DEV), yf.to(DEV)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                om, os_, of = model(x)
            om, os_, of = om.float(), os_.float(), of.float()
            loss = F.cross_entropy(om + a.la_tau * lp[0], ym, weight=cw_main)
            if a.heads == "all":
                loss = loss + F.cross_entropy(os_ + a.la_tau * lp[1], ys) + F.cross_entropy(of + a.la_tau * lp[2], yf)
                if a.lambda_h > 0:
                    agg = (F.softmax(os_, 1) @ Md).clamp_min(1e-6)
                    loss = loss + a.lambda_h * F.kl_div(agg.log(), F.softmax(om, 1), reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        pm, ps, pf = predict(model, va)
        bm = bacc(va.main_idx.values, pm.argmax(1), len(C.MAIN_CLASSES))
        bs = bacc(va.sub_idx.values, ps.argmax(1), len(C.SUB_CLASSES))
        fl = va.fine_idx.values >= 0
        bf = bacc(va.fine_idx.values[fl], pf[fl].argmax(1), NF - 1)
        score = bm if a.heads == "main" else (bm + bs) / 2
        hist.append(dict(ep=ep, loss=tot / len(dl), val_bacc_main=bm, val_bacc_sub=bs, val_bacc_fine=bf,
                         val_acc_main=float(np.mean(pm.argmax(1) == va.main_idx.values)), sec=time.time() - t0))
        print(json.dumps(hist[-1]), flush=True)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "args": vars(a), "epoch": ep, "sub2main": SUB2MAIN.tolist()},
                       os.path.join(odir, f"fold{k}_best.pt"))
    model.load_state_dict(torch.load(os.path.join(odir, f"fold{k}_best.pt"), map_location=DEV)["model"])
    save_preds(va, predict(model, va), os.path.join(odir, f"preds_fold{k}_val.csv"))
    save_preds(te, predict(model, te), os.path.join(odir, f"preds_fold{k}_test.csv"))
    n_par = sum(p.numel() for p in model.parameters())
    json.dump({"hist": hist, "best_score": best, "params": n_par, "args": vars(a), "n_train": len(tr)},
              open(os.path.join(odir, f"log_fold{k}.json"), "w"), indent=1)
    print(f"fold {k} done: best val score {best:.4f}, params {n_par / 1e6:.2f}M", flush=True)


for k in a.folds:
    run_fold(k)
