"""Does the app's image-quality gate flag the photographs the model gets wrong? (post hoc, 18 Dec 2026)

Re-implements app/app.js quality(): EXIF-oriented image drawn at 256 px width, luminance 0.299R+0.587G+0.114B,
sharpness = variance of the 4-neighbour Laplacian, brightness = mean luminance, clipped = share of pixels <5 or >250.
Thresholds are the app's (set on 333 training photos on 6 Dec, before any test result): sharp<50, bright<60 or
>200, clipped>0.20. Python resampling differs slightly from a browser canvas, so values are approximate.

Outputs ../results/quality_gate/quality_test.csv and quality_gate_summary.json:
 flag rate; main-class accuracy / balanced accuracy of the prop_mnv3 ensemble in flagged vs passed images
 (patient-cluster bootstrap CI for the accuracy difference); agreement with the dataset's own Quality/Gradability.
  python quality_gate_eval.py [--B 2000]
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import compare as K  # noqa: E402

IMG_DIR = os.path.join(ROOT, "data_external", "dermacon_official_test")
OUT = os.path.join(ROOT, "results", "quality_gate")
TEST_CSV = os.path.join(os.environ.get("DERMACON_DIR", os.path.join(ROOT, "data_external", "dermacon_in")), "kaggle_upload", "test_split-1.csv")
Q = {"sharp_min": 50.0, "bright_min": 60.0, "bright_max": 200.0, "clip_max": 0.20}


def metrics(path):
    im = Image.open(path)
    im.draft("RGB", (1024, 1024))            # fast JPEG decode at reduced scale, then exact resize to 256 wide
    im = ImageOps.exif_transpose(im).convert("RGB")
    w, h = im.size
    im = im.resize((256, round(256 * h / w)), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float64)
    g = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    L = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
    return float(L.var()), float(g.mean()), float(np.mean((g > 250) | (g < 5)))


def main(B):
    os.makedirs(OUT, exist_ok=True)
    cache = os.path.join(OUT, "quality_test.csv")
    meta = pd.read_csv(TEST_CSV)[["Image_name", "Quality", "Gradability"]]
    if os.path.exists(cache):
        q = pd.read_csv(cache)
    else:
        rows = []
        for i, n in enumerate(meta.Image_name, 1):
            s, b, c = metrics(os.path.join(IMG_DIR, n))
            rows.append((n, s, b, c))
            if i % 100 == 0:
                print(i, flush=True)
        q = pd.DataFrame(rows, columns=["image", "sharp", "bright", "clipped"])
        q["blurred"] = q.sharp < Q["sharp_min"]
        q["dark"] = q.bright < Q["bright_min"]
        q["bright_hi"] = q.bright > Q["bright_max"]
        q["glare"] = q.clipped > Q["clip_max"]
        q["flag"] = q[["blurred", "dark", "bright_hi", "glare"]].any(axis=1)
        q = q.merge(meta.rename(columns={"Image_name": "image"}), on="image")
        q.to_csv(cache, index=False)
    te, P, _, _ = K.load_run(os.path.join(ROOT, "results", "runs_local", "prop_mnv3"))
    d = te[["image", "subject", "main_idx"]].merge(q, on="image")
    assert len(d) == len(te)
    pred = P["main"].argmax(1)
    d["ok"] = pred == d.main_idx.values
    f = d.flag.values
    groups = d.groupby("subject").indices

    def dacc(idx):
        ff, oo = f[idx], d.ok.values[idx]
        if ff.sum() == 0 or (~ff).sum() == 0:
            return np.nan
        return float(oo[~ff].mean() - oo[ff].mean())

    rng = np.random.default_rng(0)
    keys = list(groups.values())
    boots = [dacc(np.concatenate([keys[i] for i in rng.integers(0, len(keys), len(keys))])) for _ in range(B)]
    boots = np.array([b for b in boots if not np.isnan(b)])
    out = {"n": int(len(d)), "thresholds": Q,
           "flag_rate": float(f.mean()), "n_flagged": int(f.sum()),
           "reasons": {k: int(d[k].sum()) for k in ("blurred", "dark", "bright_hi", "glare")},
           "acc_passed": float(d.ok[~f].mean()), "acc_flagged": float(d.ok[f].mean()) if f.any() else None,
           "bacc_passed": K.bacc(d.main_idx.values[~f], pred[~f], 8),
           "acc_diff_passed_minus_flagged": dacc(np.arange(len(d))),
           "acc_diff_ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
           "bootstrap": f"{B} resamples of {len(groups)} test subjects",
           "share_of_errors_flagged": float(f[~d.ok.values].mean()),
           "dataset_quality_crosstab": pd.crosstab(d.Quality.astype(str), d.flag).to_dict(),
           "dataset_gradability_crosstab": pd.crosstab(d.Gradability.astype(str), d.flag).to_dict(),
           "acc_by_dataset_quality": d.groupby(d.Quality.astype(str)).ok.agg(["mean", "size"]).to_dict()}
    json.dump(out, open(os.path.join(OUT, "quality_gate_summary.json"), "w"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    main(ap.parse_args().B)
