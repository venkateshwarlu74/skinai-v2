"""Parameter counts for Table 2 without checkpoints (architecture only; identical to export_deploy.py's count).
Builds the same Net as export_deploy.py (timm backbone, num_classes=0, + main/sub/fine linear heads) with
random weights and counts parameters. Writes ../results/deploy/<tag>_deploy.json ONLY if that file does not exist,
so a full Kaggle deploy JSON is never overwritten.
  python count_params.py --tags prop_mnv4m base_mnv4m prop_effb0 base_effb0 [--check prop_mnv3]
"""
import argparse, json, os
import timm, torch
import config as C

BACKBONES = {"mnv3": "mobilenetv3_large_100.ra_in1k", "mnv4m": "mobilenetv4_conv_medium.e500_r256_in1k",
             "lite0": "tf_efficientnet_lite0.in1k", "effb0": "efficientnet_b0.ra_in1k",
             "r50": "resnet50.a1_in1k", "cnxt": "convnext_tiny.fb_in22k_ft_in1k"}
NF = 25


def count(backbone):
    f = timm.create_model(backbone, pretrained=False, num_classes=0, drop_rate=0.2).eval()
    with torch.no_grad():
        d = f(torch.zeros(1, 3, 224, 224)).shape[1]
    heads = [torch.nn.Linear(d, len(C.MAIN_CLASSES)), torch.nn.Linear(d, len(C.SUB_CLASSES)), torch.nn.Linear(d, NF)]
    nb = sum(p.numel() for p in f.parameters())
    return nb + sum(p.numel() for h in heads for p in h.parameters()), nb


ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", required=True)
ap.add_argument("--check", nargs="*", default=[], help="tags with a Kaggle deploy JSON to compare against")
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "deploy"))
a = ap.parse_args()
for tag in a.check:
    ref = json.load(open(os.path.join(a.out, f"{tag}_deploy.json")))
    n, _ = count(ref["backbone"])
    print(f"check {tag}: local {n / 1e6:.6f} M vs Kaggle {ref['params_m']:.6f} M ->", "OK" if abs(n / 1e6 - ref["params_m"]) < 1e-9 else "MISMATCH")
for tag in a.tags:
    bb = BACKBONES[tag.split("_")[-1]]
    n, nb = count(bb)
    path = os.path.join(a.out, f"{tag}_deploy.json")
    print(f"{tag}: {n / 1e6:.2f} M ({bb})", "(exists, not written)" if os.path.exists(path) else "-> " + path)
    if not os.path.exists(path):
        json.dump({"tag": tag, "backbone": bb, "params_m": n / 1e6, "backbone_params_m": nb / 1e6,
                   "note": "params_m counts the backbone and all three linear heads (main 8, sub 19, fine 25); "
                           "counted locally from the architecture by count_params.py (timm %s)" % timm.__version__},
                  open(path, "w"), indent=1)
