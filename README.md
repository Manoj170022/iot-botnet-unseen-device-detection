# IoT Botnet Detection on Devices Excluded from Training

**Temporal CNN vs. tree-based classifier on N-BaIoT, evaluated with leave-one-device-out and recall at a fixed 1% false-positive rate**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25461938.svg)](https://doi.org/10.5281/zenodo.25461938)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)

> Pattern Recognition (Prof. Dr. Raja Hashim Ali) · Advanced Research Methodologies (Shan Faiz)<br>
> University of Europe for Applied Sciences, Potsdam · Winter 2026<br>
> **Authors:** Manoj Kumar Reddy Katta · Ankith Mandalmane Chandregowda

---

## 1. The problem

IoT devices such as cameras, doorbells and baby monitors are routinely hijacked into botnets like **Mirai** and **BASHLITE**. Published detectors on the N-BaIoT dataset report close to 100% detection, but they are trained and tested on **the same devices**. A real network keeps receiving device models the detector has never seen.

This project asks how well a detector works on a device that was **excluded from training**, when the false-alarm rate is held at a level a security team could actually handle (**1%**).

## 2. Approach at a glance

| Step | What we do |
|---|---|
| Data | [N-BaIoT](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot): 9 commercial IoT devices, 7,062,606 records, 115 traffic statistics per record |
| Shared classes | Only labels present on **every** device: `benign` plus the 5 BASHLITE attacks (`combo`, `junk`, `scan`, `tcp`, `udp`). Mirai is absent for 2 devices, so it is excluded |
| Input | Windows of **10 consecutive records × 115 features**, i.e. small 2-D "traffic images" |
| Split | **Leave-one-device-out (9 folds)**: train on 7 devices, validate and calibrate on 1, test on the unseen device |
| Models | **Temporal CNN** (dilated 1-D convolutions over time) · **LightGBM** (tree baseline) · **MobileNetV2** (ImageNet transfer learning) |
| Headline metric | **Attack recall at 1% FPR**, with the threshold chosen on the validation device, not the test device |
| Also reported | Achieved FPR, oracle recall@1%FPR, ROC-AUC, macro-F1, accuracy, confusion matrices, classification reports, learning curves, Grad-CAM, feature importance, per-family error analysis |
| Front end | Streamlit app: upload traffic, get per-window alarms and a verdict |

## 3. Repository structure

```
.
├── notebooks/
│   ├── iot_botnet_unseen_devices.ipynb   # main notebook (run this on Kaggle)
│   └── iot_botnet_unseen_devices.py      # same notebook as a plain script (jupytext percent format)
├── app/
│   └── streamlit_app.py                  # front end
├── models/                               # trained models + metadata.json (created by the notebook)
├── outputs/
│   ├── figures/                          # all saved figures (fig01 … fig11)
│   └── tables/                           # results_per_fold.csv, model_comparison.csv, reports …
├── data/README.md                        # how to get the dataset
├── docs/                                 # proposal and step-by-step submission guide
├── scripts/
│   ├── make_synthetic_nbaiot.py          # tiny fake dataset for the smoke test
│   └── smoke_test.sh                     # runs the full pipeline end to end in ~5 min on CPU
├── .github/workflows/smoke-test.yml      # CI: runs the smoke test on every push
├── requirements.txt
├── CITATION.cff  ·  .zenodo.json  ·  LICENSE
└── README.md
```

## 4. How to run

### Option A: Kaggle (recommended, GPU)
1. Open the notebook on Kaggle: **[Kaggle Notebook](https://www.kaggle.com/code/manojkumarreddykatta/iot-botnet-unseen-devices)**, or upload `notebooks/iot_botnet_unseen_devices.ipynb` via *Create → New Notebook → File → Import Notebook*.
2. *Add Input* → search **`mkashifn/nbaiot-dataset`** → Add.
3. *Settings*: Accelerator **GPU T4 x2** (or P100), **Internet on**. Internet is needed for the MobileNetV2 ImageNet weights.
4. **Run All**. A full run takes about 45–60 minutes. Outputs go to `/kaggle/working/outputs/` and `/kaggle/working/models/`.
5. Download `outputs/` and `models/` from the *Output* tab and copy them into this repository.

To save GPU time, set `CFG["tl_folds"] = [1, 5, 9]` so MobileNetV2 runs on only 3 folds.

### Option B: local
```bash
git clone https://github.com/Manoj170022/iot-botnet-unseen-device-detection.git
cd iot-botnet-unseen-device-detection
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put the N-BaIoT CSV files in data/nbaiot/  (see data/README.md)
jupyter notebook notebooks/iot_botnet_unseen_devices.ipynb
```

### Front end
```bash
streamlit run app/streamlit_app.py
```
The app needs `models/temporal_cnn.keras`, `lightgbm.joblib`, `scaler.joblib` and `metadata.json`, all produced by the notebook. Choose **"Use the demo file"** to try it without uploading anything, or upload any N-BaIoT CSV, e.g. `9.gafgyt.scan.csv`.

### Smoke test (no dataset needed)
```bash
bash scripts/smoke_test.sh
```
This generates a tiny synthetic dataset with N-BaIoT's layout and runs every cell. Use it to check that the environment works; its numbers mean nothing.

## 5. Dataset

| Property | Value |
|---|---|
| Name | N-BaIoT, detection of IoT botnet attacks (Meidan et al., 2018) |
| Source | UCI ML Repository #442 · Kaggle mirror `mkashifn/nbaiot-dataset` |
| Records | 7,062,606 (benign + 10 attack types) |
| Features | 115 real-valued traffic statistics (5 damped time windows × 23 stream statistics) |
| Devices | 9: 2 doorbells, 1 thermostat, 1 baby monitor, 4 security cameras, 1 webcam |
| Classes used | 6 shared: benign, gafgyt_combo, gafgyt_junk, gafgyt_scan, gafgyt_tcp, gafgyt_udp |
| "Image" type | 10 × 115 single-channel matrices (time × feature), resized to 96 × 96 × 3 for MobileNetV2 |
| Licence | CC BY 4.0 |

The dataset is **not** stored in this repository. See [`data/README.md`](data/README.md).

## 6. Results

Full run on Kaggle (GPU T4 ×2, ImageNet weights loaded): 81,000 windows, 9 leave-one-device-out folds. Values are mean ± std over the 9 unseen devices ([Kaggle notebook](https://www.kaggle.com/code/manojkumarreddykatta/iot-botnet-unseen-devices)).

| Model | Recall @ 1% FPR | Achieved FPR (target 1%) | Median achieved FPR | Devices within 1% FPR | ROC-AUC | Macro-F1 | Accuracy |
|---|---|---|---|---|---|---|---|
| Temporal CNN | 1.000 ± 0.000 | 8.5% ± 9.9% | 3.3% | 3 / 9 | 1.000 | 0.773 ± 0.005 | 0.827 |
| LightGBM | 1.000 ± 0.000 | 10.9% ± 26.6% | 2.1% | 4 / 9 | 1.000 | 0.782 ± 0.001 | 0.835 |
| MobileNetV2 (TL) | 0.999 ± 0.001 | 17.3% ± 31.8% | 0.5% | 5 / 9 | 1.000 | 0.546 ± 0.012 | 0.652 |

**Main findings**

1. **Detecting BASHLITE on an unseen device is easy; keeping false alarms down is not.** Every model catches 99.9–100% of attack windows on every held-out device (ROC-AUC 1.000). Oracle recall is also 1.000, so a perfect threshold exists for each device.
2. **The 1% false-alarm budget does not transfer between devices (RQ3, confirmed).** Thresholds chosen on the validation device land far above 1% FPR on many test devices:
   - Temporal CNN: 21% on devices 1, 4 and 8.
   - LightGBM: 81% on device 9.
   - MobileNetV2: 97% on device 1.

   Validation-device benign scores sit almost exactly at 0, so the 99th-percentile threshold is tiny (≈10⁻⁶) and very sensitive to small shifts in benign traffic. Calibration, not detection, is the open problem for unseen devices.
3. **Temporal CNN vs LightGBM (RQ1).** They tie on recall. LightGBM has the lower median FPR (2.1% vs 3.3%) and stays within 1% on more devices (4 vs 3), but it has one catastrophic device (81%). The CNN's worst case is far milder (22%), so the hypothesis that the CNN generalises better is **not supported on average**. It *is* more robust in the worst case.
4. **BASHLITE `tcp` and `udp` floods are indistinguishable in N-BaIoT's features.**
   - The temporal CNN splits both classes about 67/33 between the two labels.
   - LightGBM labels almost all `tcp` windows as `udp`.
   - This one confusion caps accuracy near 5/6 (≈ 83%) and macro-F1 near 0.78.
   - It also explains the flat loss floor of ≈ 0.25 in the CNN loss curves, close to the (2/6)·ln 2 ≈ 0.23 expected from a coin-flip between two of six classes.

   For the temporal CNN and LightGBM, every other class is recognised at ≥ 96%.
5. **Transfer learning does not help (RQ4, confirmed).** MobileNetV2 with ImageNet weights matches recall, but its macro-F1 is much lower (0.55): it also confuses `combo` with `junk`. Its false-alarm rate is the most erratic, and it costs far more compute.

Key figures (saved in `outputs/figures/`):

| File | Shows |
|---|---|
| `fig01_class_distribution.png` | windows per device × class |
| `fig02_traffic_images.png` | one example "traffic image" per class |
| `fig03a/b_cnn_*_curves.png`, `fig04a/b_mobilenet_*` | loss and accuracy curves per fold |
| `fig05_confusion_matrices.png` | pooled confusion matrices |
| `fig06_roc_curves.png` | ROC (log FPR axis) with the 1% operating point |
| `fig07_recall_at_1pct_fpr_per_device.png` | **headline**: recall@1%FPR per unseen device |
| `fig08_fpr_calibration.png` | does the 1% FPR target hold on a new device? |
| `fig09_gradcam_temporal_cnn.png` | Grad-CAM over time + most influential features |
| `fig10_lightgbm_feature_importance.png` | tree feature importance |
| `fig11_error_analysis_miss_rate.png` | miss rate per attack family × device |

## 7. Reproducibility

* Fixed seed (`42`) for Python, NumPy and TensorFlow.
* The scaler is fit on the training devices of each fold only, so nothing leaks from the test device.
* The threshold is chosen on a separate validation device.
* Every setting lives in one `CFG` dictionary at the top of the notebook.
* CI runs the full pipeline on synthetic data on every push.

## 8. Citation

If you use this code, please cite it via the Zenodo DOI (see `CITATION.cff`) and the dataset:

> Y. Meidan, M. Bohadana, Y. Mathov, Y. Mirsky, A. Shabtai, D. Breitenbacher, Y. Elovici, "N-BaIoT—Network-Based Detection of IoT Botnet Attacks Using Deep Autoencoders," *IEEE Pervasive Computing*, vol. 17, no. 3, pp. 12–22, 2018.

## 9. Licence

Code: [MIT](LICENSE). The N-BaIoT dataset is distributed by its authors under CC BY 4.0.
