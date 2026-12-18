"""Exploratory subgroup analyses on the official DermaCon-IN test set (Results 3.x). Runs locally.

  python subgroups.py [--runs prop_mnv3 base_mnv3] [--B 2000]

Output: ../results/subgroups/<tag>_subgroups.json (read by _tools/fill_results.py as source "S")
        + monk_summary.csv, tinea_summary.csv, stm_confusion.csv

Written 13 Dec 2026, AFTER the main/ablation/INT8 results were seen and BEFORE any of these analyses was run.
They are DESCRIPTIVE and EXPLORATORY: no hypothesis test, no claim of fairness or of tinea detection.

  Unit: the 5-fold ensemble (mean of fold probabilities), exactly as compare.py / evaluate.py "ensemble_test".
  Fine predictions = argmax over all 25 fine outputs (incl. 'other'), as evaluate.metrics.

  A. Monk skin tone (MST, column `mst`), groups fixed before running: 4-5 / 6 / 7 / 8-9 (MST 4 has 30 test
     images and MST 9 has 1, so they are merged with their neighbours). Per group: n images, n subjects, main
     balanced accuracy and accuracy with a 2,000-resample subject-cluster bootstrap CI, and the prop - base
     difference in main bAcc with a paired subject-cluster bootstrap CI. Balanced accuracy in a group only
     averages the classes present in that group: groups are not directly comparable and this is stated.
  B. Tinea family (India-specific): fine classes Tinea Cruris 1, Tinea Corporis 2, Tinea Faciei 7,
     Steroid Modified Tinea (STM) 9, Tinea Versicolor 12. Per class: n, subjects, recall at fine, sub (fungal)
     and main (infectious) level. For STM: where its images go (fine predictions), how many go to the
     eczema/dermatitis or psoriasis classes (fine 5, 8, 14, 18, 23 and 6), and how many non-STM images are
     predicted STM (by true class). Exact Clopper-Pearson CIs (images treated as independent; the number of
     subjects is printed beside every n so the clustering is visible). Fine/sub results only for runs whose
     fine/sub heads were trained. Also Topical Steroid Damaged Face (fine 15): fine recall and main-class recall
     against its own true main class.
"""
import argparse, json, os
import numpy as np
import pandas as pd
from scipy.stats import beta

from compare import ROOT, HEADS, bacc, load_run

OUT = os.path.join(ROOT, "results", "subgroups")
MST_GROUPS = {"4-5": (4, 5), "6": (6,), "7": (7,), "8-9": (8, 9)}
TINEA = {1: "Tinea Cruris", 2: "Tinea Corporis", 7: "Tinea Faciei", 9: "Steroid Modified Tinea", 12: "Tinea Versicolor"}
STM, TSDF = 9, 15
ECZEMA_LIKE = {5: "Eczema", 8: "Contact Dermatitis", 14: "Infected Eczema", 18: "Seborrheic Dermatitis",
               23: "Scrotal Dermatitis", 6: "Psoriasis"}
FUNGAL_SUB, INFECTIOUS_MAIN = 0, 0


def cp(k, n):
    if n == 0:
        return [float("nan"), float("nan")]
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def prop(k, n):
    return {"k": int(k), "n": int(n), "p": (k / n if n else float("nan")), "ci": cp(k, n)}


def subj_boot(te, idx, stat, B, seed=0):
    """subject-cluster bootstrap of stat(index array) within the rows idx."""
    g = te.iloc[idx].groupby("subject").indices
    rows = [idx[v] for v in g.values()]
    rng = np.random.default_rng(seed)
    vals = [stat(np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])) for _ in range(B)]
    return [float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))]


def monk(te, preds, B):
    y = te.main_idx.values
    out, rows = {}, []
    for gname, vals in MST_GROUPS.items():
        idx = np.where(te.mst.isin(vals).values)[0]
        r = {"n": int(len(idx)), "subjects": int(te.subject.iloc[idx].nunique()),
             "classes_present": int(len(set(y[idx])))}
        for tag, pm in preds.items():
            r[tag] = {"bacc": bacc(y[idx], pm[idx], 8), "acc": float(np.mean(pm[idx] == y[idx])),
                      "bacc_ci": subj_boot(te, idx, lambda s, pm=pm: bacc(y[s], pm[s], 8), B),
                      "acc_ci": subj_boot(te, idx, lambda s, pm=pm: float(np.mean(pm[s] == y[s])), B)}
        tags = list(preds)
        if len(tags) == 2:
            a, b = preds[tags[0]], preds[tags[1]]
            r["delta_bacc"] = r[tags[0]]["bacc"] - r[tags[1]]["bacc"]
            r["delta_bacc_ci"] = subj_boot(te, idx, lambda s: bacc(y[s], a[s], 8) - bacc(y[s], b[s], 8), B)
        out[gname] = r
        for tag in preds:
            rows.append({"mst": gname, "run": tag, "n": r["n"], "subjects": r["subjects"],
                         "classes": r["classes_present"], "main_bacc": r[tag]["bacc"],
                         "bacc_ci": r[tag]["bacc_ci"], "main_acc": r[tag]["acc"], "acc_ci": r[tag]["acc_ci"]})
    return out, rows


def tinea(te, P, heads):
    fine_ok = heads == "all"
    pf, ps, pm = P["fine"].argmax(1), P["sub"].argmax(1), P["main"].argmax(1)
    yf = te.fine_idx.values
    out, rows = {"fine_trained": fine_ok}, []
    for c, name in TINEA.items():
        s = yf == c
        n = int(s.sum())
        r = {"name": name, "n": n, "subjects": int(te.subject[s].nunique()),
             "main_infectious": prop(np.sum(pm[s] == INFECTIOUS_MAIN), n)}
        if fine_ok:
            r["sub_fungal"] = prop(np.sum(ps[s] == FUNGAL_SUB), n)
            r["fine_recall"] = prop(np.sum(pf[s] == c), n)
            r["fine_any_tinea"] = prop(np.sum(np.isin(pf[s], list(TINEA))), n)
        out[name] = r
        rows.append({"class": name, "n": n, "subjects": r["subjects"],
                     **{k: f"{v['p']:.3f} [{v['ci'][0]:.3f},{v['ci'][1]:.3f}] ({v['k']}/{v['n']})"
                        for k, v in r.items() if isinstance(v, dict)}})
    s = yf == TSDF
    out["Topical Steroid Damaged Face"] = {"n": int(s.sum()), "subjects": int(te.subject[s].nunique()),
                                           "main_correct": prop(np.sum(pm[s] == te.main_idx.values[s]), int(s.sum()))}
    if fine_ok:
        out["Topical Steroid Damaged Face"]["fine_recall"] = prop(np.sum(pf[s] == TSDF), int(s.sum()))
    conf = None
    if fine_ok:
        s = yf == STM
        names = {**TINEA, **ECZEMA_LIKE, 24: "other"}
        dist = pd.Series(pf[s]).map(lambda k: names.get(k, f"fine_{k}")).value_counts()
        out["stm_predicted_as"] = dist.to_dict()
        out["stm_to_eczema_like"] = prop(np.sum(np.isin(pf[s], list(ECZEMA_LIKE))), int(s.sum()))
        fp = (pf == STM) & (yf != STM)
        out["predicted_stm_total"] = int(np.sum(pf == STM))
        out["false_stm"] = {"n": int(fp.sum()),
                            "by_true_disease": te.disease[fp].value_counts().to_dict()}
        out["stm_precision"] = prop(np.sum((pf == STM) & (yf == STM)), int(np.sum(pf == STM)))
        conf = pd.DataFrame({"true": te.disease[s].values, "pred_fine": pd.Series(pf[s]).map(
            lambda k: names.get(k, f"fine_{k}")).values, "pred_main": pm[s], "subject": te.subject[s].values})
    return out, rows, conf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["prop_mnv3", "base_mnv3"])
    ap.add_argument("--runs_root", default=os.path.join(ROOT, "results", "runs_local"))
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    loaded = {t: load_run(os.path.join(a.runs_root, t)) for t in a.runs}
    te = next(iter(loaded.values()))[0].copy()
    man = pd.read_csv(os.path.join(ROOT, "code", "frozen_manifest.csv"), keep_default_na=False)
    te["disease"] = te.image.map(man.set_index("image").disease)
    assert te.disease.notna().all(), "test images missing from the frozen manifest"
    for t, (d, _, _, _) in loaded.items():
        assert (d.image.values == te.image.values).all(), f"{t}: test rows differ"
    preds = {t: P["main"].argmax(1) for t, (_, P, _, _) in loaded.items()}
    mk, mrows = monk(te, preds, a.B)
    trows_all = []
    for t, (_, P, heads, nf) in loaded.items():
        tn, trows, conf = tinea(te, P, heads)
        rep = {"run": t, "folds": nf, "unit": "5-fold ensemble, official test set", "exploratory": True,
               "monk": {g: {**{k: v for k, v in r.items() if k not in preds}, **r[t]} for g, r in mk.items()},
               "tinea": tn}
        if len(preds) == 2 and t == a.runs[0]:
            rep["monk_delta_vs"] = a.runs[1]
            for g, r in mk.items():
                rep["monk"][g]["delta_bacc"], rep["monk"][g]["delta_bacc_ci"] = r["delta_bacc"], r["delta_bacc_ci"]
        json.dump(rep, open(os.path.join(OUT, f"{t}_subgroups.json"), "w"), indent=1, default=float)
        trows_all += [{"run": t, **r} for r in trows]
        if conf is not None:
            conf.to_csv(os.path.join(OUT, f"{t}_stm_confusion.csv"), index=False)
    pd.DataFrame(mrows).to_csv(os.path.join(OUT, "monk_summary.csv"), index=False)
    pd.DataFrame(trows_all).to_csv(os.path.join(OUT, "tinea_summary.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print(pd.DataFrame(mrows).round(3).to_string(index=False))
    if len(preds) == 2:
        for g, r in mk.items():
            print(f"MST {g}: d main bAcc {r['delta_bacc']:+.3f} [{r['delta_bacc_ci'][0]:+.3f},{r['delta_bacc_ci'][1]:+.3f}]")
    print(pd.DataFrame(trows_all).to_string(index=False))
    for t in a.runs:
        tn = json.load(open(os.path.join(OUT, f"{t}_subgroups.json")))["tinea"]
        if tn.get("fine_trained"):
            print(f"\n{t} STM predicted as: {tn['stm_predicted_as']}")
            print(f"{t} STM -> eczema/psoriasis-like: {tn['stm_to_eczema_like']}")
            print(f"{t} predicted STM: {tn['predicted_stm_total']}, false: {tn['false_stm']}")


if __name__ == "__main__":
    main()
