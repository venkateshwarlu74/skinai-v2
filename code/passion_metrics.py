"""Local CPU metrics for the PASSION external test (no GPU). Reads the per-fold prediction files written by
predict_external.py (<tag>_passion_fold<k>.csv) and reports, for each run tag:

  PRIMARY  (pre-specified, 6 Dec 2026): forced 3-way balanced accuracy (fungal / parasitic / eczema) of the 5-fold
           ensemble, image level, on the main 3-way set (main3 == 1: impetigo-negative fungal, scabies, eczema),
           with a patient-cluster bootstrap 95% CI.
  SECONDARY: accuracy and macro-F1 (forced 3-way); per-fold mean +- SD; per-FST and per-country balanced accuracy;
           patient-level result (mean log group-probability over a patient's images; labels are per patient);
           'open' accuracy = the model's top-1 subclass over all 19 subclasses falls in the true group
           (no forcing); probability mass outside the three groups; 3 x 3 confusion matrix.
  SENSITIVITY (pre-specified 7 Dec 2026): group score = MAX of its subclass probabilities instead of the sum
           (fungal has 3 subclasses, the others 2, so summing favours 'fungal' under uncertainty).
  PAIRED   : --pairs a:b -> difference in ensemble bAcc (a - b) with a paired patient-cluster bootstrap.

  python passion_metrics.py --runs prop_mnv3=../results/external base_mnv3=../results/external \
         --pairs prop_mnv3:base_mnv3 --out ../results/passion
  (name=dir means: read dir/<name>_passion_fold*.csv; name may also be name=dir@<other_tag> to read another tag's files)
Outputs: passion_summary.csv, passion_fst.csv, passion_country.csv, passion_confusion.csv, passion_paired.csv,
         passion_<tag>.json
"""
import argparse, glob, json, os, re
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

GROUPS = ["fungal", "parasitic", "eczema"]          # same order as predict_external.PASSION_GROUPS
SUB_IDX = {"fungal": [0, 16, 17], "parasitic": [6, 15], "eczema": [2, 11]}
N_SUB = 19

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="name=dir[@tag]")
ap.add_argument("--pairs", nargs="*", default=[], help="a:b (a minus b)")
ap.add_argument("--out", required=True)
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def bacc(y, p):
    return float(np.mean([np.mean(p[y == c] == c) for c in range(3) if np.any(y == c)]))


def load_run(spec):
    name, rest = spec.split("=", 1)
    d, tag = (rest.split("@", 1) + [name])[:2] if "@" in rest else (rest, name)
    files = sorted(glob.glob(os.path.join(d, f"{tag}_passion_fold*.csv")))
    if not files:
        raise SystemExit(f"no files for {spec}: {os.path.join(d, tag + '_passion_fold*.csv')}")
    folds = {}
    for f in files:
        k = int(re.search(r"_fold(\d+)\.csv$", f).group(1))
        df = pd.read_csv(f)
        df = df[df.main3 == 1].sort_values("image").reset_index(drop=True)
        folds[k] = df
    base = folds[min(folds)]
    for k, df in folds.items():   # every fold file must describe the same images in the same order
        assert (df.image.values == base.image.values).all(), f"{name}: fold {k} images differ"
    return name, folds


def group_probs(df):
    return df[[f"g_{g}" for g in GROUPS]].values


def sub_probs(df):
    return df[[f"p_sub_{j}" for j in range(N_SUB)]].values


def open_correct(Ps, y):
    top = Ps.argmax(1)
    return np.array([top[i] in SUB_IDX[GROUPS[y[i]]] for i in range(len(y))])


def cluster_boot(subjects, stat_fn, B, rng):
    """stat_fn(idx) -> float; resamples patients with replacement."""
    groups = pd.Series(np.arange(len(subjects))).groupby(subjects).indices
    keys = list(groups)
    vals = []
    for _ in range(B):
        idx = np.concatenate([groups[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        vals.append(stat_fn(idx))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def patient_level(df, G):
    """mean log group-probability over each patient's images -> one prediction per patient."""
    lg = pd.DataFrame(np.log(np.clip(G, 1e-8, 1)), columns=GROUPS)
    lg["subject"] = df.subject.values
    m = lg.groupby("subject")[GROUPS].mean()
    y = df.groupby("subject").group.first().map({g: i for i, g in enumerate(GROUPS)}).loc[m.index].values
    return y, m.values.argmax(1)


rng = np.random.default_rng(a.seed)
runs = dict(load_run(s) for s in a.runs)
summary, fst_rows, ctry_rows, conf_rows, ens_cache = [], [], [], [], {}

for name, folds in runs.items():
    base = folds[min(folds)]
    y = base.group.map({g: i for i, g in enumerate(GROUPS)}).values
    subj = base.subject.values
    per_fold = {}
    for k, df in sorted(folds.items()):
        p = group_probs(df).argmax(1)
        per_fold[k] = {"acc": float(np.mean(p == y)), "bacc": bacc(y, p),
                       "f1": float(f1_score(y, p, average="macro")),
                       "open_acc": float(open_correct(sub_probs(df), y).mean())}
    G = np.mean([group_probs(df) for df in folds.values()], 0)
    Ps = np.mean([sub_probs(df) for df in folds.values()], 0)
    pred = G.argmax(1)
    ens_cache[name] = (base, y, pred)
    ci = cluster_boot(subj, lambda idx: bacc(y[idx], pred[idx]), a.B, rng)
    yp, pp = patient_level(base, G)
    # pre-specified sensitivity analysis (added 7 Dec 2026, before any PASSION result): the fungal group sums 3
    # subclasses vs 2 for the others, which favours 'fungal' when the model is unsure -> also report max-aggregation
    pred_max = np.stack([Ps[:, SUB_IDX[g]].max(1) for g in GROUPS], 1).argmax(1)
    rep = {
        "tag": name, "folds": sorted(folds), "n_images": int(len(y)), "n_patients": int(len(set(subj))),
        "class_counts": {g: int(np.sum(y == i)) for i, g in enumerate(GROUPS)},
        "per_fold": per_fold,
        "per_fold_mean_sd": {m: [float(np.mean([v[m] for v in per_fold.values()])),
                                 float(np.std([v[m] for v in per_fold.values()], ddof=1)) if len(per_fold) > 1 else 0.0]
                             for m in ("acc", "bacc", "f1", "open_acc")},
        "ensemble": {"bacc": bacc(y, pred), "bacc_ci": ci, "acc": float(np.mean(pred == y)),
                     "f1": float(f1_score(y, pred, average="macro")),
                     "recall": {g: float(np.mean(pred[y == i] == i)) for i, g in enumerate(GROUPS)},
                     "open_acc": float(open_correct(Ps, y).mean()),
                     "mass_outside_groups_median": float(np.median(1 - G.sum(1))),
                     "mass_outside_groups_mean": float(np.mean(1 - G.sum(1))),
                     "bacc_max_aggregation": bacc(y, pred_max),
                     "pred_share": {g: float(np.mean(pred == i)) for i, g in enumerate(GROUPS)}},
        "patient_level": {"n": int(len(yp)), "bacc": bacc(yp, pp), "acc": float(np.mean(yp == pp))},
    }
    for f in sorted(base.fst.dropna().unique()):
        s = base.fst.values == f
        fst_rows.append({"run": name, "fst": int(f), "n_images": int(s.sum()), "n_patients": int(len(set(subj[s]))),
                         "bacc": bacc(y[s], pred[s]), "acc": float(np.mean(pred[s] == y[s])),
                         "bacc_ci": cluster_boot(subj[s], lambda idx, s=s: bacc(y[s][idx], pred[s][idx]), a.B, rng)})
    for c in sorted(base.country.dropna().unique()):
        s = base.country.values == c
        ctry_rows.append({"run": name, "country": c, "n_images": int(s.sum()), "bacc": bacc(y[s], pred[s]),
                          "acc": float(np.mean(pred[s] == y[s]))})
    for i, gt in enumerate(GROUPS):
        conf_rows.append({"run": name, "true": gt, **{f"pred_{g}": int(np.sum((y == i) & (pred == j))) for j, g in enumerate(GROUPS)}})
    json.dump(rep, open(os.path.join(a.out, f"passion_{name}.json"), "w"), indent=1)
    e, s = rep["ensemble"], rep["per_fold_mean_sd"]
    summary.append({"run": name, "folds": len(folds), "n_img": rep["n_images"], "n_pat": rep["n_patients"],
                    "bacc_ens": "%.3f [%.3f,%.3f]" % (e["bacc"], *e["bacc_ci"]),
                    "bacc_folds": "%.3f±%.3f" % tuple(s["bacc"]), "acc_ens": "%.3f" % e["acc"],
                    "f1_ens": "%.3f" % e["f1"], "bacc_maxagg": "%.3f" % e["bacc_max_aggregation"],
                    "open_acc_ens": "%.3f" % e["open_acc"],
                    "patient_bacc": "%.3f" % rep["patient_level"]["bacc"],
                    "mass_outside_med": "%.3f" % e["mass_outside_groups_median"]})

pair_rows = []
for pr in a.pairs:
    A, B_ = pr.split(":")
    (ba, y, pa), (bb, yb, pb) = ens_cache[A], ens_cache[B_]
    assert (ba.image.values == bb.image.values).all(), "paired runs must cover the same images"
    d = bacc(y, pa) - bacc(y, pb)
    ci = cluster_boot(ba.subject.values, lambda idx: bacc(y[idx], pa[idx]) - bacc(y[idx], pb[idx]), a.B, rng)
    pair_rows.append({"a": A, "b": B_, "bacc_a": bacc(y, pa), "bacc_b": bacc(y, pb), "diff": d,
                      "ci_low": ci[0], "ci_high": ci[1],
                      "a_right_b_wrong": int(np.sum((pa == y) & (pb != y))), "a_wrong_b_right": int(np.sum((pa != y) & (pb == y)))})
    jp = os.path.join(a.out, f"passion_{A}.json")   # also in run A's JSON, for fill_results.py
    rep_a = json.load(open(jp))
    rep_a[f"paired_vs_{B_}"] = {k: v for k, v in pair_rows[-1].items() if k not in ("a", "b")}
    rep_a[f"paired_vs_{B_}"]["diff_ci"] = [pair_rows[-1]["ci_low"], pair_rows[-1]["ci_high"]]
    json.dump(rep_a, open(jp, "w"), indent=1)

pd.DataFrame(summary).to_csv(os.path.join(a.out, "passion_summary.csv"), index=False)
pd.DataFrame(fst_rows).to_csv(os.path.join(a.out, "passion_fst.csv"), index=False)
pd.DataFrame(ctry_rows).to_csv(os.path.join(a.out, "passion_country.csv"), index=False)
pd.DataFrame(conf_rows).to_csv(os.path.join(a.out, "passion_confusion.csv"), index=False)
pd.DataFrame(pair_rows).to_csv(os.path.join(a.out, "passion_paired.csv"), index=False)
print(pd.DataFrame(summary).to_string(index=False))
if pair_rows:
    print(pd.DataFrame(pair_rows).to_string(index=False))
