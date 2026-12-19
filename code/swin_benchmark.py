"""Head-to-head with the RELEASED DermaCon-IN Swin-B main-class model on the official test split (post hoc,
added 18 Dec 2026 after all pre-specified analyses; reported as such).

The authors' release (Harvard Dataverse doi:10.7910/DVN/W7OUZM) ships checkpoints/Swin_MC_best_model.pth,
train_swin_mc.py and Infer_Swin_MC.ipynb. Their script trains on METADATA/train_split.csv and uses
METADATA/test_split.csv as the validation set that selects the saved checkpoint (best validation accuracy), so
the checkpoint was chosen on the very images it is scored on here: any bias favours Swin-B.

Preprocessing is copied from their notebook: PIL open + convert('RGB') (no EXIF transpose), Resize((512, 512)),
ToTensor, Normalize(mean, std below); timm 'swin_base_patch4_window12_384', img_size=512, 8 classes in the
alphabetical order of the Main_class strings. No test-time augmentation (none in their code).

  python swin_benchmark.py extract     # test images + checkpoint -> ../data_external/ (untrusted data folder)
  python swin_benchmark.py infer       # resumable; ../results/swin_benchmark/swin_test_probs.csv
  python swin_benchmark.py compare     # vs prop/base/flatla MobileNetV3 ensembles -> swin_vs_*.json
"""
import argparse, glob, json, os, sys, time, zipfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SRC = os.environ.get("DERMACON_DIR", os.path.join(ROOT, "data_external", "dermacon_in"))   # folder with kaggle_upload/ + dataverse_files.zip
IMG_DIR = os.path.join(ROOT, "data_external", "dermacon_official_test")
CKPT_DIR = os.path.join(ROOT, "data_external", "dermacon_release_ckpt")
CKPT = os.path.join(CKPT_DIR, "Swin_MC_best_model.pth")
OUT = os.path.join(ROOT, "results", "swin_benchmark")
PROBS = os.path.join(OUT, "swin_test_probs.csv")
MEAN = [0.53749797, 0.45875554, 0.40382471]
STD = [0.21629889, 0.20366619, 0.20136241]
sys.path.insert(0, HERE)
import config as C  # noqa: E402

REL_ORDER = sorted(C.MAIN_CLASSES)            # their label index order (sorted strings)
TO_OURS = [C.MAIN_CLASSES.index(c) for c in REL_ORDER]   # their idx -> our main_idx


def test_csv():
    return pd.read_csv(os.path.join(SRC, "kaggle_upload", "test_split-1.csv"))


def extract():
    os.makedirs(IMG_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)
    need = set(test_csv().Image_name)
    got = 0
    for zn in ("DATASET_0.zip", "DATASET_1.zip"):
        with zipfile.ZipFile(os.path.join(SRC, "kaggle_upload", zn)) as z:
            for n in z.namelist():
                b = os.path.basename(n)
                if b in need:
                    dst = os.path.join(IMG_DIR, b)
                    if not os.path.exists(dst):
                        with open(dst, "wb") as f:
                            f.write(z.read(n))
                    got += 1
    print(f"test images: {got}/{len(need)}")
    if not os.path.exists(CKPT):
        with zipfile.ZipFile(os.path.join(SRC, "dataverse_files.zip")) as z:
            with z.open("checkpoints/Swin_MC_best_model.pth") as s, open(CKPT, "wb") as d:
                while True:
                    buf = s.read(1 << 24)
                    if not buf:
                        break
                    d.write(buf)
    print("checkpoint:", CKPT, os.path.getsize(CKPT))


def build_model():
    import torch
    from timm import create_model
    m = create_model("swin_base_patch4_window12_384", pretrained=False, num_classes=8, img_size=512)
    sd = torch.load(CKPT, map_location="cpu", weights_only=True)   # plain state dict; no pickle code execution
    if any(k.startswith("module.") for k in sd):
        sd = {k[7:]: v for k, v in sd.items()}
    missing, unexpected = m.load_state_dict(sd, strict=True), None
    m.eval()
    return m


def infer(threads, limit=None):
    import torch
    from PIL import Image
    from torchvision import transforms
    Image.MAX_IMAGE_PIXELS = None
    torch.set_num_threads(threads)
    os.makedirs(OUT, exist_ok=True)
    tf = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    names = list(test_csv().Image_name)
    done = set(pd.read_csv(PROBS).image) if os.path.exists(PROBS) else set()
    todo = [n for n in names if n not in done][:limit]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    if not todo:
        return
    m = build_model()
    new = not os.path.exists(PROBS)
    f = open(PROBS, "a", encoding="utf8")
    if new:
        f.write("image," + ",".join(f"q_{j}" for j in range(8)) + "\n")
    t0 = time.time()
    with torch.inference_mode():
        for i, n in enumerate(todo, 1):
            x = tf(Image.open(os.path.join(IMG_DIR, n)).convert("RGB")).unsqueeze(0)
            p = torch.softmax(m(x), 1)[0].numpy()
            f.write(n + "," + ",".join(f"{v:.7g}" for v in p) + "\n")
            if i % 10 == 0:
                f.flush()
                print(f"{i}/{len(todo)}  {(time.time() - t0) / i:.2f} s/img", flush=True)
    f.close()
    print(f"done {len(todo)} in {time.time() - t0:.0f} s", flush=True)


def load_swin():
    q = pd.read_csv(PROBS)
    P = np.zeros((len(q), 8))
    for j in range(8):
        P[:, TO_OURS[j]] = q[f"q_{j}"].values
    return q.image.values, P


def compare(B):
    import compare as K  # reuse the pre-specified statistics (McNemar exact, patient-cluster bootstrap)
    img, Ps = load_swin()
    out = {}
    for tag in ("prop_mnv3", "base_mnv3", "abl_flatla_mnv3", "prop_mnv4m", "prop_effb0",
                "fm_dinov2_b", "fm_dinov2_l", "fm_monet", "fm_biomedclip"):   # fm_*: frozen-probe baselines
        rd = os.path.join(ROOT, "results", "runs_local", tag)
        if not glob.glob(os.path.join(rd, "preds_fold*_test.csv")):
            continue
        te, P, heads, nf = K.load_run(rd)
        pos = {n: i for i, n in enumerate(img)}
        idx = np.array([pos[n] for n in te.image.values])
        assert len(idx) == len(te) == 1051
        groups = te.groupby("subject").indices
        r = K.head_compare(te, P["main"], Ps[idx], "main", B, groups)
        y = te.main_idx.values
        from sklearn.metrics import f1_score
        r["macro_f1_a"] = float(f1_score(y, P["main"].argmax(1), average="macro"))
        r["macro_f1_b"] = float(f1_score(y, Ps[idx].argmax(1), average="macro"))
        r.update(a=tag, b="released_swin_b", bootstrap=f"{B} resamples of {len(groups)} test subjects")
        out[tag] = r
        json.dump(r, open(os.path.join(OUT, f"{tag}__vs__swin.json"), "w"), indent=1)
        print(f"{tag}: bAcc {r['bacc_a']:.4f} vs Swin {r['bacc_b']:.4f}  d={r['delta_bacc']:+.4f} {r['delta_bacc_ci']}  "
              f"acc {r['acc_a']:.4f} vs {r['acc_b']:.4f} d={r['delta_acc']:+.4f} {r['delta_acc_ci']}  "
              f"F1 {r['macro_f1_a']:.3f} vs {r['macro_f1_b']:.3f}  McNemar {r['mcnemar']}")
    # Swin alone: per-class recall, check against the published numbers
    te, _, _, _ = K.load_run(os.path.join(ROOT, "results", "runs_local", "prop_mnv3"))
    pos = {n: i for i, n in enumerate(img)}
    Pt = Ps[[pos[n] for n in te.image.values]]
    y, p = te.main_idx.values, Pt.argmax(1)
    summ = {"n": int(len(y)), "acc": float((p == y).mean()), "bacc": K.bacc(y, p, 8),
            "per_class_recall": {C.MAIN_CLASSES[c]: float((p[y == c] == c).mean()) for c in range(8)},
            "published_acc": 0.7041, "published_bacc": 0.4506,
            "note": "released checkpoint selected on this test split by its authors (best validation accuracy)"}
    json.dump(summ, open(os.path.join(OUT, "swin_alone.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["extract", "infer", "compare", "check"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    if a.mode == "extract":
        extract()
    elif a.mode == "infer":
        infer(a.threads, a.limit)
    elif a.mode == "check":
        m = build_model()
        print("loaded strict OK;", sum(p.numel() for p in m.parameters()) / 1e6, "M params; order", REL_ORDER)
    else:
        compare(a.B)
