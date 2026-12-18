"""Deployment export for the app (Paper 4, Results 3.x "Deployment"): parameter counts, FP32 + INT8 ONNX, and
the FP32 -> INT8 accuracy change on the official DermaCon-IN test set. Writes runs/deploy/<tag>_deploy.json, which
_tools/fill_results.py reads as the "D" source.

Two modes:
  export (Kaggle CPU, needs torch/timm/onnx/onnxruntime; checkpoints come from the training kernels as sources)
      python export_deploy.py export --deploy_tag prop_mnv3 --tags prop_mnv3 base_mnv3 ...
  phone  (local, standard library only): merge the phone benchmark from app/bench.html into the deploy JSON
      python export_deploy.py phone --deploy_json ../results/deploy/prop_mnv3_deploy.json --bench bench_result.json

PRE-SPECIFIED rules (fixed 12 Dec 2026, before any INT8 result was seen):
  * The app uses ONE fold model (a 5-model ensemble is too slow on a phone): the fold with the highest validation
    selection score (log_fold<k>.json "best_score"; the test set is not used to choose it). --fold overrides.
  * INT8 = ONNX Runtime static post-training quantization, QDQ format, per-channel symmetric INT8 weights, UINT8
    activations, calibration on 256 training images of the same fold's training part (seed 42).
    No validation or test image is used for calibration.
  * AMENDMENT (12 Dec 2026, after a 64-image smoke run showed MinMax INT8 collapsing to 30% top-1 agreement with
    FP32; fixed before any full run): the INT8 method is CHOSEN ON VALIDATION (the fold's held-out training images).
    Candidates: int8_minmax, int8_pct (Percentile 99.99), int8_entropy, int8_pct_skip (Percentile 99.99 with the first
    conv, all squeeze-excite nodes and the three linear heads kept in float), plus fp16 as a safe fallback.
    Selected INT8 = highest validation main-class top-1 agreement with FP32 (ties: smaller file). The app ships it
    if that agreement is >= 0.95 (--min_agree), otherwise FP16 (FP32 if FP16 fails). Only FP32, the selected INT8
    and FP16 are run on the test set, once. Failed candidates are recorded, not dropped.
  * Accuracy is measured exactly like evaluate.py: centre crop 384, softmax averaged over the image and its
    horizontal flip, balanced accuracy = mean recall over classes present in the test set.
  * delta = INT8 - FP32; 95% CI from a paired patient-cluster bootstrap (2,000 resamples of test subjects).
  * latency_ms_median is ONLY the phone value (bench.html: Chrome, 5 warm-up + median of 50 single-image forward
    passes). The Kaggle CPU timing is stored separately as kaggle_cpu_ms_median and must not be reported as phone latency.
"""
import argparse, glob, json, os, sys, time

NF = 25
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------------------------- export (Kaggle)
def export(a):
    import numpy as np
    import pandas as pd
    import torch
    import torch.nn.functional as F
    import timm
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from PIL import Image
    import torchvision.transforms as T
    import config as C

    torch.set_num_threads(os.cpu_count() or 2)
    os.makedirs(a.out, exist_ok=True)

    class Net(torch.nn.Module):
        def __init__(self, backbone):
            super().__init__()
            self.f = timm.create_model(backbone, pretrained=False, num_classes=0, drop_rate=0.2)
            self.f.eval()   # probe in eval mode: MobileNetV4 has BatchNorm after pooling (fails on 1 image in train mode)
            with torch.no_grad():
                d = self.f(torch.zeros(1, 3, 224, 224)).shape[1]
            self.main = torch.nn.Linear(d, len(C.MAIN_CLASSES))
            self.sub = torch.nn.Linear(d, len(C.SUB_CLASSES))
            self.fine = torch.nn.Linear(d, NF)

        def forward(self, x):
            h = self.f(x)
            return self.main(h), self.sub(h), self.fine(h)

    def ckpts(tag):
        return {int(os.path.basename(p)[4]): p
                for p in sorted(glob.glob(a.ckpt_glob.format(tag=tag), recursive=True))}

    def load(path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        net = Net(st["args"]["backbone"]).eval()
        net.load_state_dict(st["model"])
        return net, st

    def file_mb(p):
        return os.path.getsize(p) / 2 ** 20

    # ---- 1. parameter counts for every requested tag (Results table: params column)
    for tag in a.tags:
        cks = ckpts(tag)
        if not cks:
            print(f"!! {tag}: no checkpoints found", flush=True)
            continue
        net, st = load(cks[min(cks)])
        n = sum(p.numel() for p in net.parameters())
        nb = sum(p.numel() for p in net.f.parameters())
        rec = {"tag": tag, "backbone": st["args"]["backbone"], "params_m": n / 1e6, "backbone_params_m": nb / 1e6,
               "note": "params_m counts the backbone and all three linear heads (main 8, sub 19, fine 25)"}
        path = os.path.join(a.out, f"{tag}_deploy.json")
        if tag != a.deploy_tag:
            json.dump(rec, open(path, "w"), indent=1)
        print(f"{tag}: {n / 1e6:.2f} M parameters ({st['args']['backbone']})", flush=True)

    # ---- 2. choose the app fold (validation only)
    tag = a.deploy_tag
    cks = ckpts(tag)
    if not cks:
        sys.exit(f"no checkpoints for deploy tag {tag}")
    scores = {}
    for k, p in cks.items():
        lg = os.path.join(os.path.dirname(p), f"log_fold{k}.json")
        scores[k] = json.load(open(lg))["best_score"] if os.path.exists(lg) else float("nan")
    fold = a.fold if a.fold >= 0 else max(scores, key=lambda k: (scores[k] == scores[k], scores[k]))
    print(f"validation selection scores {scores} -> app fold {fold}", flush=True)
    net, st = load(cks[fold])
    img = st["args"]["img"]

    man = pd.read_csv(a.manifest, dtype={"fst": str, "mst": str}).fillna({"exclude": ""})
    te = man[man.split == "test"].reset_index(drop=True)
    if a.limit:
        te = te.head(a.limit)
    tf = T.Compose([T.Resize(img), T.CenterCrop(img), T.ToTensor(), T.Normalize(MEAN, STD)])

    def batch(paths):
        return torch.stack([tf(Image.open(os.path.join(a.root, p)).convert("RGB")) for p in paths]).numpy()

    # ---- 3. FP32 ONNX (dynamic batch; outputs are logits named as app.js expects)
    base = os.path.join(a.out, f"{tag}_fold{fold}")
    f32, f32p = base + "_fp32.onnx", base + "_fp32_pre.onnx"
    torch.onnx.export(net, torch.zeros(1, 3, img, img), f32, input_names=["image"],
                      output_names=["main", "sub", "fine"], opset_version=17, do_constant_folding=True,
                      dynamic_axes={"image": {0: "n"}, "main": {0: "n"}, "sub": {0: "n"}, "fine": {0: "n"}},
                      dynamo=False)
    print(f"FP32 ONNX {file_mb(f32):.2f} MB", flush=True)

    # ---- 4. compression candidates (calibration: same fold's TRAINING part; never validation or test)
    tr = man[(man.split == "train") & (man.fold != fold) & (man.exclude == "")]
    va = man[(man.split == "train") & (man.fold == fold)].reset_index(drop=True)
    if a.limit:
        va = va.head(a.limit)
    cal = tr.sample(min(a.n_calib, len(tr)), random_state=42).path.tolist()

    # Calibration is fed in strides of CAL_STRIDE batches (ORT "CalibStridedMinMax", used by every calibrator):
    # MinMax merges ranges across strides exactly; Percentile/Entropy accumulate one histogram across strides.
    # Fix 13 Dec 2026 (engineering only; same 256 images, same pre-specified methods): one-shot histogram
    # calibration of 256 images ran out of RAM on Kaggle (exit 137), and ORT 1.32's CalibMaxIntermediateOutputs
    # discards MinMax batches without computing a range ("No data is collected" with 16 batches / limit 4).
    CAL_BS, CAL_STRIDE = 16, 2

    class Reader(CalibrationDataReader):
        def __init__(self, paths, bs=CAL_BS):
            self.batches = [paths[i:i + bs] for i in range(0, len(paths), bs)]
            self.set_range(0, len(self.batches))

        def __len__(self):
            return len(self.batches)

        def set_range(self, start_index, end_index):
            self.it = iter(self.batches[start_index:end_index])

        def get_next(self):
            b = next(self.it, None)
            return None if b is None else {"image": batch(b)}

    def stride_for(n_batches):   # largest stride <= CAL_STRIDE that divides the batch count (ORT requires it)
        return next(s for s in range(min(CAL_STRIDE, n_batches), 0, -1) if n_batches % s == 0)

    quant_pre_process(f32, f32p, skip_symbolic_shape=True)
    g = onnx.load(f32p).graph
    names = [n.name for n in g.node]
    first_conv = next(n.name for n in g.node if n.op_type == "Conv")
    keep_fp = [n for n in names if n == first_conv or "/se/" in n or n.startswith(("/main/", "/sub/", "/fine/"))]
    print(f"graph {len(names)} nodes; kept in float for int8_pct_skip: {len(keep_fp)} "
          f"(first conv {first_conv}, SE {sum('/se/' in n for n in keep_fp)}, "
          f"heads {sum(n.startswith(('/main/', '/sub/', '/fine/')) for n in keep_fp)})", flush=True)
    INT8 = {  # name -> (calibration method, extra options, nodes kept in float)   PRE-SPECIFIED 12 Dec 2026
        "int8_minmax": (CalibrationMethod.MinMax, {}, []),
        "int8_pct": (CalibrationMethod.Percentile, {"CalibPercentile": 99.99}, []),
        "int8_entropy": (CalibrationMethod.Entropy, {}, []),
        "int8_pct_skip": (CalibrationMethod.Percentile, {"CalibPercentile": 99.99}, keep_fp),
    }
    files, notes = {"fp32": f32}, {}
    for name, (meth, extra, excl) in INT8.items():
        path = f"{base}_{name}.onnx"
        t0 = time.time()
        try:
            quantize_static(f32p, path, Reader(cal), quant_format=QuantFormat.QDQ, per_channel=True,
                            weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8, calibrate_method=meth,
                            nodes_to_exclude=excl,
                            extra_options={"CalibStridedMinMax": stride_for(len(Reader(cal))), **extra})
            files[name] = path
            print(f"{name}: {file_mb(path):.2f} MB ({time.time() - t0:.0f} s)", flush=True)
        except Exception as e:   # recorded, never silently dropped
            notes[name] = f"failed: {type(e).__name__}: {e}"[:400]
            print(f"{name} FAILED: {notes[name]}", flush=True)
    try:
        from onnxconverter_common import float16
        m16 = float16.convert_float_to_float16(onnx.load(f32), keep_io_types=True)
        onnx.save(m16, f"{base}_fp16.onnx")
        files["fp16"] = f"{base}_fp16.onnx"
        print(f"fp16: {file_mb(files['fp16']):.2f} MB", flush=True)
    except Exception as e:
        notes["fp16"] = f"failed: {type(e).__name__}: {e}"[:400]
        print(f"fp16 FAILED: {notes['fp16']}", flush=True)
    os.remove(f32p)

    # ---- 5. predictions (same preprocessing + flip TTA as evaluate.py)
    def sm(z):
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def sessions(keys):
        out = {}
        for k in keys:
            try:
                out[k] = ort.InferenceSession(files[k], ort.SessionOptions(), providers=["CPUExecutionProvider"])
            except Exception as e:
                notes[k] = f"session failed: {type(e).__name__}: {e}"[:400]
                print(f"{k} cannot be loaded: {notes[k]}", flush=True)
        return out

    def predict(df, sess, with_torch=False):
        P = {k: [[], [], []] for k in list(sess) + (["torch"] if with_torch else [])}
        md = 0.0
        for i in range(0, len(df), a.bs):
            x = batch(df.path.iloc[i:i + a.bs])
            xf = x[:, :, :, ::-1].copy()
            if with_torch:
                with torch.no_grad():
                    o1, o2 = net(torch.from_numpy(x)), net(torch.from_numpy(xf))
                for j in range(3):
                    P["torch"][j].append((sm(o1[j].numpy()) + sm(o2[j].numpy())) / 2)
            for k, s in sess.items():
                try:
                    r1, r2 = s.run(None, {"image": x}), s.run(None, {"image": xf})
                except Exception as e:
                    notes[k] = f"run failed: {type(e).__name__}: {e}"[:400]
                    print(f"{k} failed at inference: {notes[k]}", flush=True)
                    P.pop(k, None); continue
                if k not in P:
                    continue
                if with_torch and k == "fp32":
                    md = max(md, max(float(np.abs(r1[j] - o1[j].numpy()).max()) for j in range(3)))
                for j in range(3):
                    P[k][j].append((sm(r1[j]) + sm(r2[j])) / 2)
            sess = {k: s for k, s in sess.items() if k in P}
            if i % (a.bs * 8) == 0:
                print(f"  {i}/{len(df)}", flush=True)
        return {k: [np.concatenate(v) for v in vs] for k, vs in P.items()}, md

    def bacc(y, p, k):
        rec = [np.mean(p[y == c] == c) for c in range(k) if np.any(y == c)]
        return float(np.mean(rec))

    def metrics(df, pp):
        ym, ys, yf = df.main_idx.values, df.sub_idx.values, df.fine_idx.values
        fl = yf >= 0
        pm, ps, pf = (q.argmax(1) for q in pp)
        return {"main_bacc": bacc(ym, pm, len(C.MAIN_CLASSES)), "main_acc": float(np.mean(pm == ym)),
                "sub_bacc": bacc(ys, ps, len(C.SUB_CLASSES)), "fine_bacc": bacc(yf[fl], pf[fl], NF - 1)}

    def agreement(pa, pb):
        return {h: float(np.mean(pa[j].argmax(1) == pb[j].argmax(1))) for j, h in enumerate(("main", "sub", "fine"))}

    # ---- 6. SELECTION ON VALIDATION (fold's held-out training images; the test set is not touched)
    print(f"validation: {len(va)} images, candidates {list(files)}", flush=True)
    Pv, _ = predict(va, sessions(files))
    val = {k: {"size_mb": file_mb(files[k]), **metrics(va, Pv[k]), "agreement_with_fp32": agreement(Pv[k], Pv["fp32"])}
           for k in Pv}
    ranked = sorted([k for k in val if k.startswith("int8_")],
                    key=lambda k: (-val[k]["agreement_with_fp32"]["main"], val[k]["size_mb"]))
    if not ranked:
        sys.exit("no INT8 candidate could be evaluated")
    best8 = ranked[0]
    ok8 = val[best8]["agreement_with_fp32"]["main"] >= a.min_agree
    deployed = best8 if ok8 else ("fp16" if "fp16" in val else "fp32")
    print(json.dumps(val, indent=1), flush=True)
    print(f"selected INT8 = {best8} (val agreement {val[best8]['agreement_with_fp32']['main']:.3f}); "
          f"app model = {deployed}", flush=True)

    # ---- 7. TEST: FP32, the selected INT8, FP16 (each once) + PyTorch reference
    tkeys = ["fp32", best8] + (["fp16"] if "fp16" in val else [])
    P, maxdiff = predict(te, sessions(tkeys), with_torch=True)
    res = {k: metrics(te, v) for k, v in P.items()}

    def delta_ci(k):   # paired patient-cluster bootstrap of the main balanced-accuracy change vs FP32
        rng = np.random.default_rng(42)
        ym, subj = te.main_idx.values, te.subject.values
        groups = [np.flatnonzero(subj == s) for s in np.unique(subj)]
        p32, pk = P["fp32"][0].argmax(1), P[k][0].argmax(1)
        d = []
        for _ in range(a.boot):
            idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
            d.append(bacc(ym[idx], pk[idx], 8) - bacc(ym[idx], p32[idx], 8))
        return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]

    # ---- 8. Kaggle CPU latency (batch 1, 1 thread; reference only, NOT the phone number)
    def cpu_ms(path):
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
        s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        x = batch(te.path.iloc[:1])
        for _ in range(5):
            s.run(None, {"image": x})
        t = []
        for _ in range(50):
            t0 = time.perf_counter(); s.run(None, {"image": x}); t.append(1000 * (time.perf_counter() - t0))
        return float(np.median(t))

    def block(k):
        b = {"file": os.path.basename(files[k]), "size_mb": file_mb(files[k]), **res[k],
             "kaggle_cpu_ms_median": cpu_ms(files[k])}
        if k != "fp32":
            ag = agreement(P[k], P["fp32"])
            b.update({"delta_main_bacc": res[k]["main_bacc"] - res["fp32"]["main_bacc"], "delta_main_bacc_ci": delta_ci(k),
                      "delta_main_acc": res[k]["main_acc"] - res["fp32"]["main_acc"], "top1_agreement": ag["main"],
                      "top1_agreement_sub": ag["sub"], "top1_agreement_fine": ag["fine"]})
        return b

    n = sum(p.numel() for p in net.parameters())
    out = {"tag": tag, "backbone": st["args"]["backbone"], "fold": int(fold), "fold_selection_scores": scores,
           "params_m": n / 1e6, "backbone_params_m": sum(p.numel() for p in net.f.parameters()) / 1e6,
           "input": [1, 3, img, img], "n_test": int(len(te)), "n_val": int(len(va)), "n_calib": len(cal),
           "torch_reference": res["torch"], "onnx_fp32_vs_torch_max_abs_logit_diff": maxdiff,
           "fp32": block("fp32"), "int8": {"method": best8, **block(best8)},
           "fp16": block("fp16") if "fp16" in res else None,
           "deployed": deployed, "int8_selection": {
               "rule": f"highest validation main top-1 agreement with FP32 (ties: smaller file); used in the app if "
                       f">= {a.min_agree}, else FP16 (FP32 if FP16 fails)",
               "ranking": ranked, "validation": val, "failures": notes,
               "common": "ORT static PTQ, QDQ, per-channel QInt8 weights, QUInt8 activations, "
                         f"{len(cal)} calibration images from fold {fold}'s training part"},
           "versions": {"torch": torch.__version__, "timm": timm.__version__, "onnx": onnx.__version__,
                        "onnxruntime": ort.__version__},
           "phone": None}
    json.dump(out, open(os.path.join(a.out, f"{tag}_deploy.json"), "w"), indent=1)
    keep = te[["image", "subject", "main_idx", "sub_idx", "fine_idx", "fst"]].copy()
    for k, lab in (("fp32", "fp32"), (best8, "int8"), ("fp16", "fp16")):
        if k in P:
            for j, h in enumerate(("main", "sub", "fine")):
                keep[f"{lab}_pred_{h}"] = P[k][j].argmax(1)
            keep[f"{lab}_conf_main"] = P[k][0].max(1)
    keep.to_csv(os.path.join(a.out, f"{tag}_fold{fold}_deploy_test_preds.csv"), index=False)
    print(json.dumps({k: out[k] for k in ("fold", "deployed", "fp32", "int8", "fp16")}, indent=1), flush=True)
    if maxdiff > 1e-2:
        print(f"WARNING: FP32 ONNX differs from PyTorch by {maxdiff:.4f} (logits) - check the export", flush=True)


# ------------------------------------------------------------------------------------------------- phone (local)
def phone(a):
    import statistics
    d = json.load(open(a.deploy_json, encoding="utf-8"))
    b = json.load(open(a.bench, encoding="utf-8"))
    for k in ("fp32", "int8", "fp16"):
        r = b["results"].get(k)
        if not r or not d.get(k):
            print(f"no {k} result in {a.bench}")
            continue
        if len(r["ms"]) < 50:
            sys.exit(f"{k}: only {len(r['ms'])} timed runs; the protocol needs 50")
        if os.path.basename(r["file"]) != d[k]["file"]:
            sys.exit(f"{k}: benchmark used {r['file']}, deploy JSON describes {d[k]['file']}")
        d[k]["latency_ms_median"] = statistics.median(r["ms"])
        q = statistics.quantiles(r["ms"], n=4)
        d[k]["latency_ms_iqr"] = [q[0], q[2]]
        d[k]["latency_runs"] = len(r["ms"])
    d["phone"] = {"device": a.device, "browser": b.get("user_agent"), "threads_requested": b.get("threads"),
                  # ORT Web uses more than one WASM thread only in a cross-origin-isolated page; GitHub Pages is not
                  "threads_effective": b.get("threads") if b.get("cross_origin_isolated") else 1,
                  "cross_origin_isolated": b.get("cross_origin_isolated"), "ort_web": b.get("ort_version"),
                  "date": b.get("date"), "warmup": b.get("warmup"),
                  "note": "single-image forward pass (one view); the app runs two views (flip TTA) per photo"}
    json.dump(d, open(a.deploy_json, "w", encoding="utf-8"), indent=1)
    print("merged phone latency:", {k: d[k].get("latency_ms_median") for k in ("fp32", "int8", "fp16") if d.get(k)})


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="mode", required=True)
    e = sp.add_parser("export")
    e.add_argument("--deploy_tag", default="prop_mnv3")
    e.add_argument("--tags", nargs="*", default=[], help="tags that only need a parameter count")
    e.add_argument("--fold", type=int, default=-1, help="-1 = best validation selection score")
    e.add_argument("--ckpt_glob", default="/kaggle/input/**/runs/{tag}/fold*_best.pt")
    e.add_argument("--manifest", default="../manifest.csv")
    e.add_argument("--root", default="..", help="folder that contains cache/")
    e.add_argument("--out", default="../runs/deploy")
    e.add_argument("--n_calib", type=int, default=256)
    e.add_argument("--bs", type=int, default=32)
    e.add_argument("--boot", type=int, default=2000)
    e.add_argument("--min_agree", type=float, default=0.95, help="validation agreement needed to ship INT8")
    e.add_argument("--limit", type=int, default=0, help="smoke test: first N test images")
    p = sp.add_parser("phone")
    p.add_argument("--deploy_json", required=True)
    p.add_argument("--bench", required=True, help="JSON saved from app/bench.html")
    p.add_argument("--device", default="realme NARZO 70 Pro 5G (RMX3868, Dimensity 7050, 8 GB RAM, Android 16)")
    a = ap.parse_args()
    export(a) if a.mode == "export" else phone(a)


if __name__ == "__main__":
    main()
