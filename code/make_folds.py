"""Build the frozen label manifest for DermaCon-IN (metadata only, no images) and the 5 patient-level CV folds.

Run locally once; the output code/frozen_manifest.csv is shipped to Kaggle so folds never depend on the
sklearn version there.
  python make_folds.py --meta <dir with Skin_Metadata-1.csv, train_split-1.csv, test_split-1.csv>
"""
import argparse, collections, csv, hashlib, json, os
from sklearn.model_selection import StratifiedGroupKFold
import config as C

ap = argparse.ArgumentParser()
ap.add_argument("--meta", required=True)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "frozen_manifest.csv"))
a = ap.parse_args()

def read(name):
    with open(os.path.join(a.meta, name), encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))

meta = read("Skin_Metadata-1.csv")
tr_rows, te_rows = read("train_split-1.csv"), read("test_split-1.csv")
test_names = {r["Image_name"] for r in te_rows}
site_cols = [k for k in tr_rows[0] if k.startswith("Body_part_")]
sites = {r["Image_name"]: [k[len("Body_part_"):] for k in site_cols if float(r[k] or 0) > 0] for r in tr_rows + te_rows}

# region map check: every released site must map, and report the mapping for the Methods
region_map = {s[len("Body_part_"):]: C.site_to_region(s[len("Body_part_"):]) for s in site_cols}

train_meta = [r for r in meta if r["Image_name"] not in test_names]
cnt = collections.Counter(r["Disease_label"] for r in train_meta)
FINE = sorted([d for d, n in cnt.items() if n >= C.FINE_MIN_TRAIN], key=lambda d: (-cnt[d], d))

rows = []
for r in meta:
    name = r["Image_name"]
    regs = sorted({region_map[s] for s in sites.get(name, [])})
    rows.append({
        "image": name, "subject": r["Subject_ID"], "split": "test" if name in test_names else "train",
        "main": r["Main_class"], "sub": r["Sub_class"], "disease": r["Disease_label"],
        "main_idx": C.MAIN_CLASSES.index(r["Main_class"]), "sub_idx": C.SUB_CLASSES.index(r["Sub_class"]),
        "fine_idx": FINE.index(r["Disease_label"]) if r["Disease_label"] in FINE else -1,
        "fst": r["Fitzpatrick"].replace("FST ", ""), "mst": r["Monk_skin_tone"].replace("MST ", ""),
        "sex": r["Sex"], "age": r["Age"], "confidence": r["Confidence"],
        "regions": "|".join(regs), "n_sites": len(sites.get(name, [])),
        "lesion_group": r["Subject_ID"] + "::" + r["Body_part"],   # same patient + same body part = same lesion (app: 2-3 photos)
        "fold": -1,
    })

tr = [x for x in rows if x["split"] == "train"]
sgkf = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
for k, (_, va) in enumerate(sgkf.split(tr, [x["sub_idx"] for x in tr], [x["subject"] for x in tr])):
    for i in va:
        tr[i]["fold"] = k

with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
info = {"fine_classes": FINE, "fine_train_counts": [cnt[d] for d in FINE], "region_map": region_map,
        "n_train": len(tr), "n_test": len(rows) - len(tr),
        "fold_sizes": collections.Counter(x["fold"] for x in tr),
        "md5": hashlib.md5(open(a.out, "rb").read()).hexdigest()}
json.dump(info, open(os.path.splitext(a.out)[0] + "_info.json", "w"), indent=1, default=str)
print(json.dumps({k: info[k] for k in ("n_train", "n_test", "fold_sizes", "md5")}, default=str))
print(len(FINE), "fine classes:", FINE)
print("regions:", collections.Counter(region_map.values()))
# leakage checks
subj_fold = collections.defaultdict(set)
for x in tr:
    subj_fold[x["subject"]].add(x["fold"])
assert all(len(v) == 1 for v in subj_fold.values()), "patient in two folds"
assert not ({x["subject"] for x in tr} & {x["subject"] for x in rows if x["split"] == "test"}), "patient in train and test"
print("checks OK: no patient in two folds, no patient in train and test")
