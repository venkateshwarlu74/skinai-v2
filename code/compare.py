"""Paired comparisons on the official DermaCon-IN test set (Methods 2.x "Statistics"): McNemar's exact test for
accuracy and a paired patient-cluster bootstrap for differences in balanced accuracy and accuracy. Runs locally.

  python compare.py pair  --a runs_local/prop_mnv3 --b runs_local/base_mnv3 [--primary]
  python compare.py pool  --run runs_local/prop_mnv3          # single image vs lesion pooling (298 test images)
  python compare.py int8  --preds ../results/deploy/prop_mnv3_fold2_deploy_test_preds.csv
  python compare.py all   --runs_root ../results/runs_local   # every pre-specified comparison whose inputs exist

Output: ../results/compare/<name>.json (read by _tools/fill_results.py as source "C") + compare_summary.csv.

PRE-SPECIFIED (12 Dec 2026, before any comparison was run):
  * Unit: the 5-fold ensemble (mean of fold probabilities), main head, exactly as evaluate.py "ensemble_test".
  * PRIMARY comparison: prop_mnv3 vs base_mnv3 on main-class balanced accuracy (paired cluster bootstrap CI;
    "significant" = CI excludes 0). McNemar on main-class accuracy is reported alongside. All other comparisons
    (ablations, other backbones, pooling, INT8) are secondary and are reported with Holm-adjusted McNemar p-values
    within their family, and are described as exploratory.
  * Sub/fine heads are compared only when BOTH runs trained them (the flat baseline has untrained sub/fine heads).
  * McNemar: exact two-sided binomial test on the discordant pairs (b, c). Pooling makes images of one lesion
    share a prediction, so the pooling McNemar treats images as independent; the lesion-group cluster bootstrap
    is the main pooling result and McNemar is given for completeness.
  * Bootstrap: 2,000 resamples of test subjects (lesion groups for pooling), seed 0.
"""
import argparse, glob, json, math, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "results", "compare")
HEADS = {"main": 8, "sub": 19, "fine": 25}
KCLS = {"main": 8, "sub": 19, "fine": 24}
LAB = {"main": "main_idx", "sub": "sub_idx", "fine": "fine_idx"}
SECONDARY = [("prop_mnv3", "abl_nola_mnv3"), ("prop_mnv3", "abl_noh_mnv3"), ("prop_mnv3", "abl_flatla_mnv3"),
             ("abl_flatla_mnv3", "base_mnv3")] + \
            [(f"prop_{b}", f"base_{b}") for b in ("mnv4m", "lite0", "effb0", "r50", "cnxt")]


def bacc(y, p, k):
    rec = [np.mean(p[y == c] == c) for c in range(k) if np.any(y == c)]
    return float(np.mean(rec)) if rec else float("nan")


def mcnemar(ok_a, ok_b):
    """exact two-sided McNemar; b = A right & B wrong, c = A wrong & B right."""
    b, c = int(np.sum(ok_a & ~ok_b)), int(np.sum(~ok_a & ok_b))
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
    return {"b_a_only": b, "c_b_only": c, "n_discordant": n, "p_exact": p}


def cluster_boot(groups, stat, B, seed=0):
    rng = np.random.default_rng(seed)
    keys = list(groups.values())
    vals = [stat(np.concatenate([keys[i] for i in rng.integers(0, len(keys), len(keys))])) for _ in range(B)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def load_run(rd):
    """5-fold ensemble probabilities on the test set + which heads were trained."""
    fs = sorted(glob.glob(os.path.join(rd, "preds_fold*_test.csv")))
    if not fs:
        raise FileNotFoundError(f"no preds_fold*_test.csv in {rd}")
    dfs = [pd.read_csv(f) for f in fs]
    te = dfs[0]
    for d in dfs[1:]:
        assert (d.image.values == te.image.values).all(), "test rows differ between folds"
    P = {h: np.mean([d[[f"p_{h}_{j}" for j in range(HEADS[h])]].values for d in dfs], 0) for h in HEADS}
    heads = "all"
    lg = glob.glob(os.path.join(rd, "log_fold*.json"))
    if lg:
        heads = json.load(open(lg[0]))["args"].get("heads", "all")
    return te, P, heads, len(fs)


def head_compare(te, Pa, Pb, h, B, groups):
    y = te[LAB[h]].values
    keep = y >= 0
    pa, pb = Pa.argmax(1), Pb.argmax(1)
    oka, okb = (pa == y), (pb == y)
    k = KCLS[h]

    def d_bacc(idx):
        idx = idx[keep[idx]]
        return bacc(y[idx], pa[idx], k) - bacc(y[idx], pb[idx], k)

    def d_acc(idx):
        idx = idx[keep[idx]]
        return float(np.mean(oka[idx]) - np.mean(okb[idx]))

    allidx = np.arange(len(y))
    return {"n": int(keep.sum()),
            "bacc_a": bacc(y[keep], pa[keep], k), "bacc_b": bacc(y[keep], pb[keep], k),
            "acc_a": float(oka[keep].mean()), "acc_b": float(okb[keep].mean()),
            "delta_bacc": d_bacc(allidx), "delta_bacc_ci": cluster_boot(groups, d_bacc, B),
            "delta_acc": d_acc(allidx), "delta_acc_ci": cluster_boot(groups, d_acc, B),
            "mcnemar": mcnemar(oka[keep], okb[keep]),
            "per_class_recall_a": [float(np.mean(pa[y == c] == c)) if np.any(y == c) else None for c in range(k)],
            "per_class_recall_b": [float(np.mean(pb[y == c] == c)) if np.any(y == c) else None for c in range(k)]}


def pair(dir_a, dir_b, B, primary=False):
    ta, Pa, ha, na = load_run(dir_a)
    tb, Pb, hb, nb = load_run(dir_b)
    assert (ta.image.values == tb.image.values).all(), "the two runs have different test rows"
    groups = ta.groupby("subject").indices
    a_tag, b_tag = os.path.basename(dir_a.rstrip("/\\")), os.path.basename(dir_b.rstrip("/\\"))
    heads = ["main"] + (["sub", "fine"] if ha == "all" and hb == "all" else [])
    rep = {"a": a_tag, "b": b_tag, "folds": [na, nb], "primary": primary, "unit": "5-fold ensemble",
           "bootstrap": f"{B} resamples of {len(groups)} test subjects",
           "heads_compared": heads, **{h: head_compare(ta, Pa[h], Pb[h], h, B, groups) for h in heads}}
    return f"{a_tag}__vs__{b_tag}", rep


def pool_cmp(rd, B):
    te, P, heads, _ = load_run(rd)
    tag = os.path.basename(rd.rstrip("/\\"))
    multi = te.groupby("lesion_group")["image"].transform("count").values > 1
    rep = {"run": tag, "unit": "5-fold ensemble, images in multi-image lesion groups",
           "note": "McNemar treats images as independent; the lesion-group bootstrap CI is the main result"}
    for h in (["main", "sub", "fine"] if heads == "all" else ["main"]):
        logP = np.log(np.clip(P[h], 1e-8, 1))
        pooled = logP.copy()
        for _, idx in te.groupby("lesion_group").indices.items():
            if len(idx) > 1:
                pooled[idx] = logP[idx].mean(0)
        y = te[LAB[h]].values
        sel = np.flatnonzero(multi & (y >= 0))
        oks, okp = P[h].argmax(1)[sel] == y[sel], pooled.argmax(1)[sel] == y[sel]
        g = te.iloc[sel].reset_index(drop=True).groupby("lesion_group").indices
        stat = lambda idx: float(np.mean(okp[idx]) - np.mean(oks[idx]))
        rep[h] = {"n_images": int(len(sel)), "n_groups": len(g), "acc_single": float(oks.mean()),
                  "acc_pooled": float(okp.mean()), "delta_acc": stat(np.arange(len(sel))),
                  "delta_acc_ci": cluster_boot(g, stat, B), "mcnemar": mcnemar(okp, oks)}
    return f"pool_{tag}", rep


def int8_cmp(csv, B):
    d = pd.read_csv(csv)
    groups = d.groupby("subject").indices
    rep = {"file": os.path.basename(csv), "a": "int8", "b": "fp32", "unit": "single app fold model"}
    for h in ("main", "sub", "fine"):
        y = d[LAB[h]].values
        P8, P32 = np.eye(HEADS[h])[d[f"int8_pred_{h}"].values], np.eye(HEADS[h])[d[f"fp32_pred_{h}"].values]
        rep[h] = head_compare(d, P8, P32, h, B, groups)
    tag = os.path.basename(csv).split("_deploy_test_preds")[0]
    return f"int8_{tag}", rep


def save(name, rep):
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
    m = rep.get("main", {})
    print(f"{name}: " + (f"dBAcc {m['delta_bacc']:+.3f} [{m['delta_bacc_ci'][0]:+.3f},{m['delta_bacc_ci'][1]:+.3f}]  "
                         if "delta_bacc" in m else f"dAcc {m['delta_acc']:+.3f} [{m['delta_acc_ci'][0]:+.3f},"
                                                     f"{m['delta_acc_ci'][1]:+.3f}]  ")
          + f"McNemar b={m['mcnemar']['b_a_only']} c={m['mcnemar']['c_b_only']} p={m['mcnemar']['p_exact']:.4f}")


def run_all(root, B):
    done = []
    pa, pb = os.path.join(root, "prop_mnv3"), os.path.join(root, "base_mnv3")
    if os.path.isdir(pa) and os.path.isdir(pb):
        done.append(pair(pa, pb, B, primary=True))
    sec = [pair(os.path.join(root, x), os.path.join(root, y), B)
           for x, y in SECONDARY if os.path.isdir(os.path.join(root, x)) and os.path.isdir(os.path.join(root, y))]
    if sec:   # Holm within the secondary model-comparison family (main-head McNemar)
        adj = holm([r["main"]["mcnemar"]["p_exact"] for _, r in sec])
        for (_, r), p in zip(sec, adj):
            r["main"]["mcnemar"]["p_holm"] = p
            r["holm_family"] = [n for n, _ in sec]
    done += sec
    if os.path.isdir(pa):
        done.append(pool_cmp(pa, B))
    for csv in sorted(glob.glob(os.path.join(ROOT, "results", "deploy", "*_deploy_test_preds.csv"))):
        done.append(int8_cmp(csv, B))
    rows = []
    for name, rep in done:
        save(name, rep)
        m = rep["main"]
        rows.append({"comparison": name, "primary": rep.get("primary", False), "n": m.get("n", m.get("n_images")),
                     "delta_bacc": m.get("delta_bacc"), "delta_bacc_ci": m.get("delta_bacc_ci"),
                     "delta_acc": m["delta_acc"], "delta_acc_ci": m["delta_acc_ci"],
                     "mcnemar_b": m["mcnemar"]["b_a_only"], "mcnemar_c": m["mcnemar"]["c_b_only"],
                     "p_exact": m["mcnemar"]["p_exact"], "p_holm": m["mcnemar"].get("p_holm")})
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(OUT, "compare_summary.csv"), index=False)
        print("wrote", os.path.join(OUT, "compare_summary.csv"))
    else:
        print("nothing to compare under", root)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="mode", required=True)
    p = sp.add_parser("pair"); p.add_argument("--a", required=True); p.add_argument("--b", required=True)
    p.add_argument("--primary", action="store_true")
    q = sp.add_parser("pool"); q.add_argument("--run", required=True)
    r = sp.add_parser("int8"); r.add_argument("--preds", required=True)
    s = sp.add_parser("all"); s.add_argument("--runs_root", default=os.path.join(ROOT, "results", "runs_local"))
    for x in (p, q, r, s):
        x.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    if a.mode == "pair":
        save(*pair(a.a, a.b, a.B, a.primary))
    elif a.mode == "pool":
        save(*pool_cmp(a.run, a.B))
    elif a.mode == "int8":
        save(*int8_cmp(a.preds, a.B))
    else:
        run_all(a.runs_root, a.B)


if __name__ == "__main__":
    main()
