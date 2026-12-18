"""Local: PASSION images -> 448-px cache (EXIF applied, no metadata) + passion_manifest.csv, for a PRIVATE Kaggle
dataset used only by this project's kernels (licence: non-commercial, no sharing of the data or download link).
Mapping to DermaCon-IN subclass groups (main external analysis = impetigo-negative Fungal/Scabies/Eczema):
  Fungal -> fungal, Scabies -> parasitic, Eczema -> eczema.  'Others' and impetigo-positive kept with flags.
  python prep_passion.py --src <...\\PASSION_MICCAI_2024> --split <...\\labels\\PASSION_split.csv> --out <dir>
"""
import argparse, glob, os
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from PIL import Image, ImageOps
import config as C

Image.MAX_IMAGE_PIXELS = 200_000_000          # some PASSION photos are ~108 MP (genuine camera images)
ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--workers", type=int, default=3)
a = ap.parse_args()
GROUP = {"Fungal": "fungal", "Scabies": "parasitic", "Eczema": "eczema"}


def work(job):
    src, dst = job
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    w, h = im.size
    s = C.IMG_CACHE_SHORT / min(w, h)
    if s < 1:
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    im.save(dst, quality=95)
    return os.path.basename(src), w, h


if __name__ == "__main__":
    lab = pd.read_csv(os.path.join(a.src, "label.csv")).merge(pd.read_csv(a.split), on="subject_id", how="left")
    os.makedirs(os.path.join(a.out, "cache_passion"), exist_ok=True)
    imgs = sorted(glob.glob(os.path.join(a.src, "images", "*.jpg")))
    jobs = [(p, os.path.join(a.out, "cache_passion", os.path.basename(p))) for p in imgs]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(work, jobs, chunksize=8))
    rows = []
    for name, w, h in res:
        sid = name.rsplit("_", 1)[0]
        r = lab[lab.subject_id == sid].iloc[0]
        rows.append({"image": name, "subject": sid, "path": f"cache_passion/{name}", "orig_w": w, "orig_h": h,
                     "condition": r.conditions_PASSION, "impetigo": int(r.impetig), "group": GROUP.get(r.conditions_PASSION, ""),
                     "main3": int(r.conditions_PASSION in GROUP and r.impetig == 0), "fst": int(r.fitzpatrick),
                     "age": r.age, "sex": r.sex, "country": r.country, "body_loc": r.body_loc, "passion_split": r.Split})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "passion_manifest.csv"), index=False)
    print(len(rows), "images cached;", sum(r["main3"] for r in rows), "in the main 3-way set")
