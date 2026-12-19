"""Write app/model/config.json: class lists, display names, body-site log-prior tables, site lambdas, fallback
thresholds and the image-quality gate. Values that come from training (lambdas, thresholds) are read from an
evaluate.py JSON when given; otherwise placeholders are written and the file is marked "placeholder": true.
  python export_app_config.py [--eval ../results/eval/prop_mnv3_eval.json] [--model_file model.onnx --model_name ...]
                              [--fold 2] [--site_lambda 0]
--fold: take the fallback thresholds (and site lambdas) of the fold model that the app ships, not the median over folds.
--site_lambda: override every site-prior weight. The app config of 19 Dec 2026 uses 0: the prior gave no measurable
  benefit (manuscript 3.3), and evaluate.py chose the fallback thresholds on probabilities WITHOUT the prior, so the
  app reproduces exactly the evaluated pipeline (pooling + fallback on the network's own probabilities).
"""
import argparse, collections, json, os
import numpy as np
import pandas as pd
import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--eval", default=None)
ap.add_argument("--model_file", default="model.onnx")
ap.add_argument("--model_name", default="SKIN.AI v2")
ap.add_argument("--fold", default=None, help="fold whose thresholds/lambdas to use (default: median over folds)")
ap.add_argument("--site_lambda", type=float, default=None, help="override all site-prior weights")
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__))
man = pd.read_csv(os.path.join(here, "frozen_manifest.csv")).fillna({"regions": ""})
info = json.load(open(os.path.join(here, "frozen_manifest_info.json")))
tr = man[man.split == "train"]
fine = info["fine_classes"] + ["Other condition"]
fine_parent = [tr[tr.disease == d]["sub"].mode()[0] for d in info["fine_classes"]] + [None]


def logprior(col, k):
    y = tr[col].values
    if col == "fine_idx":
        y = np.where(y >= 0, y, k - 1)
    cnt = np.ones((k, len(C.REGIONS)))
    for yy, regs in zip(y, tr.regions):
        for r in filter(None, regs.split("|")):
            cnt[yy, C.REGIONS.index(r)] += 1
    return np.round(np.log(cnt / cnt.sum(1, keepdims=True)), 4).tolist()


def short(s):
    return (s.replace("Infectious skin conditions -", "Infection: ").replace("Inflammatory skin diseases", "Inflammatory")
             .replace("Sebacious", "Sebaceous").replace("Keratanisation", "Keratinisation").replace("  ", " "))


cfg = {"placeholder": a.eval is None, "model_file": a.model_file, "model_name": a.model_name,
       "input_size": C.IMG_SIZE, "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
       "regions": C.REGIONS,
       "classes": {"main": C.MAIN_CLASSES, "sub": C.SUB_CLASSES, "fine": fine, "fine_parent": fine_parent,
                   "main_display": [short(m) for m in C.MAIN_CLASSES], "sub_display": [short(s) for s in C.SUB_CLASSES]},
       "site_logprior": {"main": logprior("main_idx", len(C.MAIN_CLASSES)), "sub": logprior("sub_idx", len(C.SUB_CLASSES)),
                         "fine": logprior("fine_idx", len(fine))},
       "site_lambda": {"main": 0.5, "sub": 0.5, "fine": 0.5},
       "thresholds": {"fine": 0.6, "sub": 0.5},
       "quality": {"sharp_min": 50.0, "bright_min": 60.0, "bright_max": 200.0, "clip_max": 0.20}}   # ~1st/99th percentiles of 333 DermaCon-IN training photos (6 Dec)
if a.eval:
    ev = json.load(open(a.eval))
    if a.fold is not None:
        k = str(a.fold)
        cfg["site_lambda"] = {h: float(ev["site"][h][k]["lambda"]) for h in ("main", "sub", "fine")}
        fbk = ev["fallback"][k]
        cfg["thresholds"] = {"fine": float(fbk["t_fine"]), "sub": float(fbk["t_sub"])}
        cfg["source"] = {"eval": os.path.basename(a.eval), "fold": int(a.fold),
                         "fallback_target_met_on_val": bool(fbk["target_met_on_val"])}
    else:
        cfg["site_lambda"] = {h: float(np.median([v["lambda"] for v in ev["site"][h].values()])) for h in ("main", "sub", "fine")}
        fb = ev["fallback"].values()
        cfg["thresholds"] = {"fine": float(np.median([x["t_fine"] for x in fb])), "sub": float(np.median([x["t_sub"] for x in fb]))}
if a.site_lambda is not None:
    cfg["site_lambda"] = {h: a.site_lambda for h in ("main", "sub", "fine")}
out = os.path.join(os.path.dirname(here), "app", "model", "config.json")
json.dump(cfg, open(out, "w"), indent=0)
print("wrote", out, "(placeholder values)" if cfg["placeholder"] else "", "lambda", cfg["site_lambda"], "thr", cfg["thresholds"])
