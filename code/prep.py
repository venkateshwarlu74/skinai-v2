"""Kaggle CPU stage: DermaCon-IN images -> resized cache + near-duplicate audit + manifest.csv.

- EXIF orientation applied, then the shorter side is resized to config.IMG_CACHE_SHORT (aspect kept), JPEG q95.
- Near duplicates ACROSS different patients: dHash (64-bit) Hamming <= 6, confirmed by NCC >= 0.95 on 64x64
  grey thumbnails. If a train image duplicates a test image of another patient, the TRAIN copy is excluded
  (the official test set stays intact for comparison with the published benchmark).
Outputs in the working dir: manifest.csv, dup_pairs.csv, prep_report.json, cache/ (zipped by the runner).
"""
import argparse, csv, glob, json, os, zipfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image, ImageOps
import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--out", default="/kaggle/working")
ap.add_argument("--input", default="/kaggle/input")
ap.add_argument("--limit", type=int, default=0, help="local test: only the first N images")
a = ap.parse_args()


def find_images():
    roots = glob.glob(os.path.join(a.input, "**", "Skin_Metadata*.csv"), recursive=True)
    base = os.path.dirname(roots[0]) if roots else a.input
    idx = {}
    for p in glob.glob(os.path.join(a.input, "**", "*.*"), recursive=True):
        if p.lower().endswith((".jpg", ".jpeg", ".png")):
            idx[os.path.basename(p)] = p
    if len(idx) < 5000 and not a.limit:   # archives kept zipped
        tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "dermacon_in")
        for zp in glob.glob(os.path.join(base, "**", "DATASET_*.zip"), recursive=True) + \
                  []:
            zipfile.ZipFile(zp).extractall(tmp)
        for p in glob.glob(os.path.join(tmp, "**", "*.*"), recursive=True):
            if p.lower().endswith((".jpg", ".jpeg", ".png")):
                idx[os.path.basename(p)] = p
    return idx


def dhash(g):  # g: PIL grey
    s = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (s[:, 1:] > s[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def work(job):
    name, src, dst = job
    try:
        im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
        w, h = im.size
        s = C.IMG_CACHE_SHORT / min(w, h)
        if s < 1:
            im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
        im.save(dst, quality=95)
        g = im.convert("L")
        thumb = np.asarray(g.resize((64, 64), Image.BILINEAR), dtype=np.float32).flatten()
        thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
        return name, w, h, dhash(g), thumb.astype(np.float16), None
    except Exception as e:  # noqa
        return name, 0, 0, 0, None, repr(e)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    rows = list(csv.DictReader(open(os.path.join(here, "frozen_manifest.csv"), encoding="utf-8")))
    idx = find_images()
    if a.limit:   # local smoke test: only images that are present
        rows = [r for r in rows if r["image"] in idx][:a.limit]
    cache = os.path.join(a.out, "cache")
    os.makedirs(cache, exist_ok=True)
    missing = [r["image"] for r in rows if r["image"] not in idx]
    jobs = [(r["image"], idx[r["image"]], os.path.join(cache, r["image"])) for r in rows if r["image"] in idx]
    print(f"{len(rows)} manifest rows, {len(idx)} image files found, {len(missing)} missing", flush=True)
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, out in enumerate(ex.map(work, jobs, chunksize=16)):
            res[out[0]] = out
            if i % 500 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    errors = {k: v[5] for k, v in res.items() if v[5]}
    ok = [r for r in rows if r["image"] in res and not res[r["image"]][5]]

    # near-duplicate audit across different patients
    names = [r["image"] for r in ok]
    subj = {r["image"]: r["subject"] for r in ok}
    split = {r["image"]: r["split"] for r in ok}
    H = np.array([res[n][3] for n in names], dtype=np.uint64)
    T = np.stack([res[n][4].astype(np.float32) for n in names])
    pairs = []
    for i in range(len(names)):
        x = np.bitwise_xor(H[i + 1:], H[i])
        ham = np.array([bin(int(v)).count("1") for v in x])
        for j in np.nonzero(ham <= 6)[0] + i + 1:
            if subj[names[i]] == subj[names[j]]:
                continue
            ncc = float(T[i] @ T[j] / T.shape[1])
            pairs.append((names[i], names[j], int(ham[j - i - 1]), round(ncc, 4)))
    dup = [p for p in pairs if p[3] >= 0.95]
    exclude = {}
    for n1, n2, _, ncc in dup:
        s1, s2 = split[n1], split[n2]
        if s1 != s2:                               # train copy of a test image -> drop train copy
            exclude[n1 if s1 == "train" else n2] = "dup_of_test"
        else:                                      # same split, different patients -> keep first, drop second
            exclude.setdefault(n2, f"dup_within_{s1}")
    with open(os.path.join(a.out, "dup_pairs.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["img1", "img2", "hamming", "ncc"]); w.writerows(pairs)

    fields = list(rows[0]) + ["path", "orig_w", "orig_h", "exclude"]
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in ok:
            n = r["image"]
            w.writerow({**r, "path": f"cache/{n}", "orig_w": res[n][1], "orig_h": res[n][2],
                        "exclude": exclude.get(n, "")})
    rep = {"rows": len(rows), "cached": len(ok), "missing": missing, "errors": errors,
           "candidate_pairs": len(pairs), "dup_pairs_ncc95": len(dup), "excluded": exclude,
           "test_images_kept": sum(1 for r in ok if r["split"] == "test")}
    json.dump(rep, open(os.path.join(a.out, "prep_report.json"), "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, (list, dict)) else len(v)) for k, v in rep.items()}), flush=True)
    assert not missing and not errors, "missing or unreadable images"


if __name__ == "__main__":
    main()
