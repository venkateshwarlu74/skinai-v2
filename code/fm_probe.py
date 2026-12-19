"""Linear probe on frozen foundation-model features (post hoc, added 18 Dec 2026; reported as such).

Same folds as our networks: for fold k the probe is fitted on official-train images outside fold k (duplicates
excluded, as in train.py) and selected on fold k; the five fold probes are averaged on the official test split.
Probe: standardised features -> multinomial L2 logistic regression (sklearn objective, L-BFGS in PyTorch). To give the foundation model its best fair
chance, the regularisation C and the imbalance treatment are chosen per fold by validation balanced accuracy:
  none      plain cross-entropy
  balanced  class-weighted cross-entropy (N / (K n_c))
  la        post hoc logit adjustment, log p - log prior (tau = 1; Menon et al. 2021)
No test image is used for any choice.

  python fm_probe.py --name dinov2_l     # reads ../results/fm/features/dinov2_l.npz
Outputs ../results/runs_local/fm_<name>/preds_fold<k>_{val,test}.csv + log_fold<k>.json (compare.py format)
"""
import argparse, json, os, time, warnings
import numpy as np, pandas as pd
import torch
torch.set_num_threads(int(os.environ.get('PROBE_THREADS', '2')))
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--feat_dir", default=os.path.join(ROOT, "results", "fm", "features"))
ap.add_argument("--manifest", default=os.path.join(ROOT, "results", "prep", "manifest.csv"))
ap.add_argument("--Cs", nargs="+", type=float, default=[0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3])
a = ap.parse_args()
K, NS, NF = 8, 19, 25
COLS = ["image", "subject", "split", "fold", "main_idx", "sub_idx", "fine_idx", "fst", "mst", "sex", "age",
        "regions", "lesion_group"]

z = np.load(os.path.join(a.feat_dir, f"{a.name}.npz"), allow_pickle=True)
pos = {n: i for i, n in enumerate(z["image"])}
E = z["emb"]
man = pd.read_csv(a.manifest, dtype={"fst": str, "mst": str}).fillna({"exclude": "", "regions": ""})
# test rows in the same order as our runs, so compare.py can pair them
order = pd.read_csv(os.path.join(ROOT, "results", "runs_local", "prop_mnv3", "preds_fold0_test.csv"), usecols=["image"])
te = man.set_index("image").loc[order.image].reset_index()
out_dir = os.path.join(ROOT, "results", "runs_local", f"fm_{a.name}")
os.makedirs(out_dir, exist_ok=True)


class LogReg:
    """Multinomial L2 logistic regression with sklearn's objective (C * sum of weighted sample losses +
    0.5 ||W||^2, bias unpenalised), solved full-batch with L-BFGS in PyTorch (at most 300 iterations; sklearn's lbfgs was too slow here)."""
    def __init__(self, C, class_weight=None):
        self.C, self.cw = C, class_weight

    def fit(self, x, y):
        torch.manual_seed(0)
        X_ = torch.tensor(x, dtype=torch.float64); Y_ = torch.tensor(y)
        w = torch.ones(K, dtype=torch.float64)
        if self.cw == "balanced":
            cnt = torch.bincount(Y_, minlength=K).double()
            w = len(y) / (K * cnt.clamp(min=1))
        sw = w[Y_]
        W = torch.zeros(X_.shape[1], K, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(K, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=300, tolerance_grad=1e-5, tolerance_change=1e-10,
                                history_size=20, line_search_fn="strong_wolfe")
        n = len(y)
        def closure():
            opt.zero_grad()
            ce = torch.nn.functional.cross_entropy(X_ @ W + b, Y_, reduction="none")
            loss = (sw * ce).sum() / n + (W ** 2).sum() / (2 * self.C * n)   # sklearn objective / (C n)
            loss.backward()
            return loss
        opt.step(closure)
        self.W, self.b = W.detach(), b.detach()
        return self

    def predict_proba(self, x):
        z = torch.tensor(x, dtype=torch.float64) @ self.W + self.b
        return torch.softmax(z, 1).numpy()


def bacc(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in range(K) if np.any(y == c)]))


def X(df):
    return E[[pos[n] for n in df.image.values]]


def save(df, P, path):
    o = df[COLS].reset_index(drop=True).copy()
    for j in range(K):
        o[f"p_main_{j}"] = P[:, j]
    for h, n in (("sub", NS), ("fine", NF)):   # not trained: uniform, never compared (heads = main)
        for j in range(n):
            o[f"p_{h}_{j}"] = 1.0 / n
    o.to_csv(path, index=False)


def predict(clf, sc, x, treat, logprior):
    P = clf.predict_proba(sc.transform(x))
    if treat == "la":
        L = np.log(np.clip(P, 1e-12, None)) - logprior
        P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
    return P


summary = []
for k in range(5):
    t0 = time.time()
    done = [os.path.join(out_dir, f) for f in (f"log_fold{k}.json", f"preds_fold{k}_val.csv", f"preds_fold{k}_test.csv")]
    if all(os.path.exists(f) for f in done):   # resume: a finished fold is deterministic (seed 0), reuse it
        rec = {x: v for x, v in json.load(open(done[0])).items() if x != "args"}
        summary.append(rec)
        print(f"fold {k}: reused (val bAcc {rec['val_bacc']:.4f}, test bAcc {rec['test_bacc']:.4f})", flush=True)
        continue
    tr = man[(man.split == "train") & (man.fold != k) & (man.exclude == "")]
    va = man[(man.split == "train") & (man.fold == k)]
    ytr, yva = tr.main_idx.values, va.main_idx.values
    sc = StandardScaler().fit(X(tr))
    xtr, xva = sc.transform(X(tr)), X(va)
    cnt = np.bincount(ytr, minlength=K).astype(float)
    logprior = np.log((cnt + 1) / (cnt + 1).sum())
    best = None
    for C in a.Cs:
        for cw in (None, "balanced"):
            clf = LogReg(C, cw).fit(xtr, ytr)
            for treat in (["balanced"] if cw else ["none", "la"]):
                s = bacc(yva, predict(clf, sc, xva, treat, logprior).argmax(1))
                if best is None or s > best[0]:
                    best = (s, C, treat, clf)
    s, C, treat, clf = best
    save(va, predict(clf, sc, xva, treat, logprior), os.path.join(out_dir, f"preds_fold{k}_val.csv"))
    Pte = predict(clf, sc, X(te), treat, logprior)
    save(te, Pte, os.path.join(out_dir, f"preds_fold{k}_test.csv"))
    rec = {"fold": k, "val_bacc": s, "C": C, "treatment": treat, "n_train": int(len(tr)),
           "test_bacc": bacc(te.main_idx.values, Pte.argmax(1)), "test_acc": float((Pte.argmax(1) == te.main_idx.values).mean())}
    json.dump({"args": {"heads": "main", "probe": "frozen features + logistic regression", "features": a.name,
                        "C_grid": a.Cs, "treatments": ["none", "balanced", "la"]}, **rec},
              open(os.path.join(out_dir, f"log_fold{k}.json"), "w"), indent=1)
    summary.append(rec)
    print(f"fold {k}: val bAcc {s:.4f} (C={C}, {treat}); test bAcc {rec['test_bacc']:.4f} acc {rec['test_acc']:.4f} "
          f"[{time.time() - t0:.0f}s]", flush=True)
json.dump(summary, open(os.path.join(out_dir, "probe_summary.json"), "w"), indent=1)
