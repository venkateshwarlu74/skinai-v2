# SKIN.AI v2: on-device triage of common dermatoses in Indian patients

Code for the manuscript *On-device triage of common dermatoses in Indian patients: logit-adjusted mobile networks compared with a released transformer benchmark*
(Katineedi and Mudigonda; under review). The repository contains training, evaluation, deployment and
app code. It does **not** contain images, labels or model weights.

## Data
* **DermaCon-IN** (development set): Harvard Dataverse, doi:10.7910/DVN/W7OUZM (CC BY-NC-SA 4.0; request access
  from its providers). We use its official train/test split.
* **PASSION** (external test): request access from the PASSION project; its licence does not allow sharing.

`splits/folds.csv` lists, for each DermaCon-IN image name, the subject, the official split and our cross-validation
fold (5-fold stratified group k-fold by subject, seed 42). No labels are included; they come from the dataset.

## Layout
| Path | Purpose |
|---|---|
| `code/prep.py` | EXIF rotation, 448-px cache, cross-patient duplicate audit (dHash + NCC) |
| `code/make_folds.py`, `code/config.py` | label tables, folds, body regions |
| `code/train.py` | training (`--heads main/all`, `--la_tau` logit adjustment, `--lambda_h` hierarchy term, `--imb sampler/cw` comparators) |
| `code/evaluate.py`, `code/compare.py` | fold/ensemble metrics, patient-cluster bootstrap, McNemar, Holm |
| `code/subgroups.py` | Monk skin tone and tinea-family analyses |
| `code/predict_external.py`, `code/passion_metrics.py` | PASSION external validation |
| `code/swin_benchmark.py` | head-to-head with the released DermaCon-IN Swin-B checkpoint |
| `code/fm_features.py`, `code/fm_probe.py`, `code/compare_fm.py` | post hoc linear probes on frozen foundation-model features (BiomedCLIP, DINOv2-B/L, MONET) and paired comparison |
| `code/quality_gate_eval.py` | evaluation of the app's image-quality gate |
| `code/export_deploy.py`, `code/count_params.py` | ONNX FP32/FP16/INT8 export, phone benchmark merge |
| `code/export_app_config.py` | app configuration (classes, site priors, thresholds, quality gate) |
| `tools/kaggle_launch.py` | builds the Kaggle kernels used for training (T4 GPU) |
| `app/` | progressive web app (ONNX Runtime Web); place your own `model/model.onnx`; run `python app/get_ort_offline.py` to work offline (otherwise ONNX Runtime Web loads from the CDN) |

## Typical run
```
python code/prep.py                      # needs the DermaCon-IN files
python code/train.py --tag prop_mnv3 --folds 0 1 2 3 4 --heads all --la_tau 1 --lambda_h 0.5
python code/evaluate.py ...              # see the docstrings at the top of each script
```
Python 3.11+, PyTorch 2.x, timm 1.0, torchvision, pandas, scikit-learn, onnx/onnxruntime for export.

## Intended use
Research prototype only. It is not a medical device and must not be used for diagnosis. The DermaCon-IN terms do
not permit real-time diagnostic deployment without clinical validation.

## Licence
Code: MIT (see LICENSE). Data and any weights trained on DermaCon-IN remain under the dataset's licence.
