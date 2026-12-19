"""Frozen foundation-model features for a linear-probe baseline (post hoc, added 18 Dec 2026; reported as such).

Each backbone is used FROZEN (no fine-tuning). For every DermaCon-IN image (official train and test splits) we
store the image embedding, averaged over the image and its horizontal flip (the same flip TTA as our models).
The probe itself (logistic regression on the training folds) runs on CPU in fm_probe.py.

Backbones (each is tried; one that cannot be downloaded is logged and skipped):
  dinov2_b   timm vit_base_patch14_dinov2.lvd142m, 448 px, CLS token      (general self-supervised, LVD-142M)
  dinov2_l   timm vit_large_patch14_dinov2.lvd142m, 448 px, CLS token     (general self-supervised, LVD-142M)
  monet      CLIP ViT-L/14 image embedding, 224 px                         (dermatology image-text model, MONET)
  biomedclip open_clip BiomedCLIP ViT-B/16 image embedding, 224 px         (biomedical image-text model)

  python fm_features.py [--models dinov2_b dinov2_l monet biomedclip] [--limit N]
Outputs (../fm_features/): <name>.npz (image, emb), <name>_info.json (GMAC per image, embedding size, source)
"""
import argparse, json, os, subprocess, sys, time, traceback
import numpy as np, pandas as pd, torch
from PIL import Image
import torchvision.transforms as T

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["dinov2_b", "dinov2_l", "monet", "biomedclip"])
ap.add_argument("--manifest", default="../manifest.csv")
ap.add_argument("--root", default="..")
ap.add_argument("--out", default="../fm_features")
ap.add_argument("--limit", type=int)
ap.add_argument("--bs", type=int, default=32)
a = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
man = pd.read_csv(a.manifest)
man = man[man.split.isin(["train", "test"])].reset_index(drop=True)
if a.limit:
    man = man.head(a.limit)
IMNET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
CLIP = ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))


def tf(size, norm):
    return T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size),
                      T.ToTensor(), T.Normalize(*norm)])


def build(name):
    """-> (encode(x) -> embedding tensor, transform, size, source string, image-encoder modules)"""
    if name.startswith("dinov2"):
        import timm
        arch = {"dinov2_b": "vit_base_patch14_dinov2.lvd142m", "dinov2_l": "vit_large_patch14_dinov2.lvd142m"}[name]
        m = timm.create_model(arch, pretrained=True, num_classes=0, img_size=448).eval().to(DEV)
        return m, tf(448, IMNET), 448, f"timm {arch} (img_size 448, CLS token)", [m]
    if name == "monet":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers"], check=False)
        from transformers import CLIPModel
        last = None
        for rid in ("chanwkim/monet", "suinleelab/monet"):
            try:
                cm = CLIPModel.from_pretrained(rid).eval().to(DEV)
                # explicit projection (newer transformers return an output object from get_image_features)
                enc = lambda x, cm=cm: cm.visual_projection(cm.vision_model(pixel_values=x).pooler_output)
                return (enc, tf(224, CLIP), 224, f"Hugging Face {rid} (CLIP ViT-L/14 image embedding)",
                        [cm.vision_model, cm.visual_projection])
            except Exception as e:  # try the next repository id
                last = e
        raise RuntimeError(f"MONET weights not found: {last}")
    if name == "biomedclip":
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "open_clip_torch"], check=False)
        import open_clip
        rid = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        model, _, pre = open_clip.create_model_and_transforms(rid)
        model = model.eval().to(DEV)
        return (lambda x, m=model: m.encode_image(x)), pre, 224, f"open_clip {rid} (image embedding)", [model.visual]
    raise ValueError(name)


def gmac(enc, size):
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.zeros(1, 3, size, size, device=DEV)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        enc(x)
    return fc.get_total_flops() / 2 / 1e9


for name in a.models:
    t0 = time.time()
    try:
        enc, tfm, size, src, mods = build(name)
        g = gmac(enc, size)
        embs = []
        with torch.no_grad():
            for i in range(0, len(man), a.bs):
                x = torch.stack([tfm(Image.open(os.path.join(a.root, p)).convert("RGB")) for p in man.path[i:i + a.bs]])
                x = x.to(DEV)
                with torch.autocast(DEV, enabled=DEV == "cuda"):
                    e = (enc(x).float() + enc(torch.flip(x, dims=[3])).float()) / 2
                embs.append(e.cpu().numpy())
                if i % (a.bs * 40) == 0:
                    print(f"{name}: {i}/{len(man)}  {(time.time() - t0) / 60:.1f} min", flush=True)
        E = np.concatenate(embs).astype(np.float32)
        np.savez_compressed(os.path.join(a.out, f"{name}.npz"), image=man.image.values, emb=E)
        info = {"name": name, "source": src, "img": size, "dim": int(E.shape[1]), "n": int(len(E)),
                "gmac_per_pass": g, "params_m": sum(p.numel() for m in mods for p in m.parameters()) / 1e6,
                "minutes": (time.time() - t0) / 60}   # params: image encoder only
        json.dump(info, open(os.path.join(a.out, f"{name}_info.json"), "w"), indent=1)
        print(f"{name}: done {E.shape}, {g:.1f} GMAC, {info['minutes']:.1f} min", flush=True)
        del enc, mods
        torch.cuda.empty_cache()
    except Exception:
        print(f"{name}: FAILED\n{traceback.format_exc()}", flush=True)
        json.dump({"name": name, "error": traceback.format_exc()},
                  open(os.path.join(a.out, f"{name}_info.json"), "w"), indent=1)
