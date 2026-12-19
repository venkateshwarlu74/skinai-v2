"""Post hoc comparison (added 19 Dec 2026, after all main results): proposed MobileNetV3-Large ensemble vs linear
probes on frozen foundation-model features (fm_probe.py). Same unit and tests as compare.py (5-fold ensembles,
paired patient-cluster bootstrap, 2,000 resamples, McNemar exact); Holm adjustment within this family of four.

  python compare_fm.py [--a prop_mnv3] [--fms biomedclip dinov2_b dinov2_l monet]
Output: ../results/compare/<a>__vs__fm_<name>.json + compare_fm_summary.csv
"""
import argparse, os
import pandas as pd
from compare import pair, save, holm, ROOT, OUT

ap = argparse.ArgumentParser()
ap.add_argument("--a", default="prop_mnv3")
ap.add_argument("--fms", nargs="+", default=["biomedclip", "dinov2_b", "dinov2_l", "monet"])
ap.add_argument("--B", type=int, default=2000)
a = ap.parse_args()
rr = os.path.join(ROOT, "results", "runs_local")
res = [pair(os.path.join(rr, a.a), os.path.join(rr, f"fm_{m}"), a.B) for m in a.fms]
adj = holm([r["main"]["mcnemar"]["p_exact"] for _, r in res])
rows = []
for (name, r), p in zip(res, adj):
    r["main"]["mcnemar"]["p_holm"] = p
    r["holm_family"] = [n for n, _ in res]
    r["post_hoc"] = "added 19 Dec 2026 after the main results"
    save(name, r)
    m = r["main"]
    rows.append({"comparison": name, "bacc_a": m["bacc_a"], "bacc_b": m["bacc_b"], "acc_a": m["acc_a"],
                 "acc_b": m["acc_b"], "delta_bacc": m["delta_bacc"], "delta_bacc_ci": m["delta_bacc_ci"],
                 "delta_acc": m["delta_acc"], "delta_acc_ci": m["delta_acc_ci"],
                 "mcnemar_b": m["mcnemar"]["b_a_only"], "mcnemar_c": m["mcnemar"]["c_b_only"],
                 "p_exact": m["mcnemar"]["p_exact"], "p_holm": p,
                 "recall_b": [None if x is None else round(x, 3) for x in m["per_class_recall_b"]]})
pd.DataFrame(rows).to_csv(os.path.join(OUT, f"compare_fm_summary_{a.a}.csv"), index=False)
print("wrote", os.path.join(OUT, f"compare_fm_summary_{a.a}.csv"))
