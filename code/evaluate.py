"""Local CPU evaluation from saved predictions (no GPU). For each run directory:
  1. per-fold test metrics (mean +- SD over the 5 fold models) and the 5-fold ensemble with patient-cluster
     bootstrap 95% CIs: accuracy, balanced accuracy, macro-F1, macro-AUROC for main / sub / fine heads
  2. body-site prior: log p(c|x) + lambda * mean_r log P(r|c); P(r|c) Laplace-smoothed from the training rows of
     that fold; lambda chosen on the fold's validation set (grid), then applied to test
  3. lesion pooling: images of the same patient and body part (lesion_group) -> mean log-probabilities
  4. fallback decoding: fine if p_fine >= t_f (and not 'other'), else sub if p_sub >= t_s, else main;
     thresholds chosen on validation so each emitted level is correct >= --target of the time
  5. per-Fitzpatrick-type metrics
  python evaluate.py --runs ../results/prop_mnv3 ../results/base_mnv3 --manifest frozen_manifest.csv --out ../results/eval
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--manifest", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen_manifest.csv"))
ap.add_argument("--out", required=True)
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--target", type=float, default=0.85)
ap.add_argument("--lambdas", default="0,0.25,0.5,0.75,1,1.5,2")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
HEADS = {"main": len(C.MAIN_CLASSES), "sub": len(C.SUB_CLASSES), "fine": 25}
LAB = {"main": "main_idx", "sub": "sub_idx", "fine": "fine_idx"}
man = pd.read_csv(a.manifest).fillna({"regions": ""})
RNG = np.random.default_rng(0)


def probs(df, head):
    return df[[f"p_{head}_{j}" for j in range(HEADS[head])]].values


def bacc(y, p, k):
    rec = [np.mean(p[y == c] == c) for c in range(k) if np.any(y == c)]
    return float(np.mean(rec))


def metrics(y, P, head):
    k = HEADS[head] if head != "fine" else 24
    keep = y >= 0
    y, P = y[keep], P[keep]
    if len(y) == 0:
        return {"n": 0, "acc": float("nan"), "bacc": float("nan"), "f1": float("nan"), "auroc": float("nan"), "top3": float("nan")}
    pred = P.argmax(1)
    out = {"n": int(len(y)), "acc": float(np.mean(pred == y)), "bacc": bacc(y, pred, k),
           "f1": float(f1_score(y, pred, average="macro", labels=sorted(set(y))))}
    cls = [c for c in range(k) if 0 < np.sum(y == c) < len(y)]
    out["auroc"] = float(np.mean([roc_auc_score(y == c, P[:, c]) for c in cls])) if cls else float("nan")
    if head == "main":
        out["top3"] = float(np.mean([y[i] in np.argsort(-P[i])[:3] for i in range(len(y))]))
    return out


def cluster_boot(df, fn, B):
    groups = df.groupby("subject").indices
    keys = list(groups)
    vals = []
    for _ in range(B):
        idx = np.concatenate([groups[keys[i]] for i in RNG.integers(0, len(keys), len(keys))])
        vals.append(fn(df.iloc[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def region_loglik(train_rows, head, lam_rows):
    """mean over the image's regions of log P(region | class); Laplace alpha = 1."""
    k = HEADS[head]
    y = train_rows[LAB[head]].values
    if head == "fine":
        y = np.where(y >= 0, y, k - 1)
    cnt = np.ones((k, len(C.REGIONS)))
    for yy, regs in zip(y, train_rows.regions):
        for r in filter(None, regs.split("|")):
            cnt[yy, C.REGIONS.index(r)] += 1
    logp = np.log(cnt / cnt.sum(1, keepdims=True))
    L = np.zeros((len(lam_rows), k))
    for i, regs in enumerate(lam_rows.regions):
        rs = [C.REGIONS.index(r) for r in regs.split("|") if r]
        if rs:
            L[i] = logp[:, rs].mean(1)
    return L


def softmax_log(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def pool(df, P):
    """replace each image's probabilities with the mean log-probability of its lesion group."""
    logP = np.log(np.clip(P, 1e-8, 1))
    out = logP.copy()
    for _, idx in df.reset_index(drop=True).groupby("lesion_group").indices.items():
        if len(idx) > 1:
            out[idx] = logP[idx].mean(0)
    return softmax_log(out)


def fallback(Pm, Ps, Pf, tf, ts):
    lvl = np.where((Pf.max(1) >= tf) & (Pf.argmax(1) != 24), 2, np.where(Ps.max(1) >= ts, 1, 0))
    return lvl


def fallback_eval(df, Pm, Ps, Pf, tf, ts):
    lvl = fallback(Pm, Ps, Pf, tf, ts)
    ok = np.where(lvl == 2, Pf.argmax(1) == df.fine_idx.values,
                  np.where(lvl == 1, Ps.argmax(1) == df.sub_idx.values, Pm.argmax(1) == df.main_idx.values))
    return {"correct_at_emitted_level": float(ok.mean()),
            "share_fine": float(np.mean(lvl == 2)), "share_sub": float(np.mean(lvl == 1)), "share_main": float(np.mean(lvl == 0)),
            "prec_fine": float(ok[lvl == 2].mean()) if np.any(lvl == 2) else None,
            "prec_sub": float(ok[lvl == 1].mean()) if np.any(lvl == 1) else None,
            "prec_main": float(ok[lvl == 0].mean()) if np.any(lvl == 0) else None,
            "wrong_specific_rate": float(np.mean((lvl == 2) & ~ok))}


def choose_thresholds(df, Pm, Ps, Pf):
    grid = np.round(np.arange(0.3, 0.96, 0.05), 2)
    best = (0.95, 0.95, -1)
    for tf in grid:
        sel = (Pf.max(1) >= tf) & (Pf.argmax(1) != 24)
        if sel.sum() < 10 or np.mean(Pf.argmax(1)[sel] == df.fine_idx.values[sel]) < a.target:
            continue
        for ts in grid:
            lvl = fallback(Pm, Ps, Pf, tf, ts)
            s1 = lvl == 1
            if s1.sum() and np.mean(Ps.argmax(1)[s1] == df.sub_idx.values[s1]) < a.target:
                continue
            spec = np.mean(lvl == 2) * 2 + np.mean(lvl == 1)          # prefer more specific answers
            if spec > best[2]:
                best = (float(tf), float(ts), float(spec))
    # third value: was the target met on validation? If no grid point qualifies, the search keeps its start value
    # (0.95, 0.95) without meeting the target; this flag (added 14 Dec 2026) records that, nothing else changes.
    return best[0], best[1], best[2] >= 0


def evaluate_run(rd):
    tag = os.path.basename(rd.rstrip("/\\"))
    folds = sorted(int(os.path.basename(p)[10]) for p in glob.glob(os.path.join(rd, "preds_fold*_test.csv")))
    rep = {"tag": tag, "folds": folds, "per_fold": {}, "site": {}, "fallback": {}}
    test_sum = {h: 0 for h in HEADS}
    test_site_sum = {h: 0 for h in HEADS}
    te = None
    lam_grid = [float(x) for x in a.lambdas.split(",")]
    for k in folds:
        va = pd.read_csv(os.path.join(rd, f"preds_fold{k}_val.csv")).fillna({"regions": ""})
        te = pd.read_csv(os.path.join(rd, f"preds_fold{k}_test.csv")).fillna({"regions": ""})
        trn = man[(man.split == "train") & (man.fold != k)]
        rep["per_fold"][k] = {h: metrics(te[LAB[h]].values, probs(te, h), h) for h in HEADS}
        site_te = {}
        for h in HEADS:
            Lv, Lt = region_loglik(trn, h, va), region_loglik(trn, h, te)
            lv, lt = np.log(np.clip(probs(va, h), 1e-8, 1)), np.log(np.clip(probs(te, h), 1e-8, 1))
            yv = va[LAB[h]].values
            kk = HEADS[h] if h != "fine" else 24
            sc = [bacc(yv[yv >= 0], (lv + lam * Lv)[yv >= 0].argmax(1), kk) for lam in lam_grid]
            lam = lam_grid[int(np.argmax(sc))]
            rep["site"].setdefault(h, {})[k] = {"lambda": lam, "val_bacc_by_lambda": sc}
            site_te[h] = softmax_log(lt + lam * Lt)
            test_sum[h] = test_sum[h] + probs(te, h)
            test_site_sum[h] = test_site_sum[h] + site_te[h]
        rep["per_fold"][k].update({f"{h}_site": metrics(te[LAB[h]].values, site_te[h], h) for h in HEADS})
        tf, ts, met = choose_thresholds(va, probs(va, "main"), probs(va, "sub"), probs(va, "fine"))
        rep["fallback"][k] = {"t_fine": tf, "t_sub": ts, "target_met_on_val": bool(met),
                              "val": fallback_eval(va, probs(va, "main"), probs(va, "sub"), probs(va, "fine"), tf, ts),
                              "test": fallback_eval(te, probs(te, "main"), probs(te, "sub"), probs(te, "fine"), tf, ts)}
    # summaries over folds
    summ = {}
    for key in rep["per_fold"][folds[0]]:
        for m in rep["per_fold"][folds[0]][key]:
            v = [rep["per_fold"][k][key][m] for k in folds]
            summ[f"{key}.{m}"] = [float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0]
    rep["summary_mean_sd"] = summ
    # 5-fold ensemble on the official test set, with patient-cluster bootstrap CIs
    ens = {}
    for h in HEADS:
        for name, S in (("", test_sum[h]), ("_site", test_site_sum[h])):
            P = S / len(folds)
            m = metrics(te[LAB[h]].values, P, h)
            kk = HEADS[h] if h != "fine" else 24
            def fn(d, P=P, h=h, kk=kk):
                idx = d.index.values
                y = te[LAB[h]].values[idx]; keep = y >= 0
                return bacc(y[keep], P[idx][keep].argmax(1), kk)
            m["bacc_ci"] = cluster_boot(te, fn, a.B)
            ens[h + name] = m
            if h == "main" and name == "":
                np.save(os.path.join(a.out, f"{tag}_ens_main.npy"), P)
    # lesion pooling on images that belong to multi-image lesion groups
    grp = te.groupby("lesion_group")["image"].transform("count") > 1
    for h in ("main", "sub", "fine"):
        P = test_sum[h] / len(folds)
        Pp = pool(te, P)
        y = te[LAB[h]].values
        sel = grp.values & (y >= 0)
        ens[f"{h}_pool"] = {"n_images": int(sel.sum()), "n_groups": int(te[sel].lesion_group.nunique()),
                            "acc_single": float(np.mean(P[sel].argmax(1) == y[sel])),
                            "acc_pooled": float(np.mean(Pp[sel].argmax(1) == y[sel]))}
    # per-FST (ensemble, main + sub)
    fst = {}
    for f in ["3", "4", "5", "6"]:
        s = te.fst.astype(str).values == f
        fst[f] = {h: metrics(te[LAB[h]].values[s], (test_sum[h] / len(folds))[s], h)["bacc"] for h in ("main", "sub")}
        fst[f]["n"] = int(s.sum())
    rep["ensemble_test"], rep["fst"] = ens, fst
    json.dump(rep, open(os.path.join(a.out, f"{tag}_eval.json"), "w"), indent=1)
    return rep


rows = []
for rd in a.runs:
    r = evaluate_run(rd)
    s, e = r["summary_mean_sd"], r["ensemble_test"]
    rows.append({"run": r["tag"], "folds": len(r["folds"]),
                 "main_acc": "%.3f±%.3f" % tuple(s["main.acc"]), "main_bacc": "%.3f±%.3f" % tuple(s["main.bacc"]),
                 "main_bacc_ens": "%.3f [%.3f,%.3f]" % (e["main"]["bacc"], *e["main"]["bacc_ci"]),
                 "main_bacc_site_ens": "%.3f" % e["main_site"]["bacc"],
                 "sub_bacc": "%.3f±%.3f" % tuple(s["sub.bacc"]), "fine_bacc": "%.3f±%.3f" % tuple(s["fine.bacc"]),
                 "main_pool": "%.3f->%.3f" % (e["main_pool"]["acc_single"], e["main_pool"]["acc_pooled"]),
                 "fallback_ok": "%.3f" % np.mean([r["fallback"][k]["test"]["correct_at_emitted_level"] for k in r["folds"]])})
pd.DataFrame(rows).to_csv(os.path.join(a.out, "summary.csv"), index=False)
print(pd.DataFrame(rows).to_string(index=False))
