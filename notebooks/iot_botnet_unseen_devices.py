# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # IoT Botnet Detection on Devices Excluded from Training
# ## Temporal CNN vs. Tree-Based Classifier under Leave-One-Device-Out Evaluation
#
# **Course:** Pattern Recognition (Prof. Dr. Raja Hashim Ali), University of Europe for Applied Sciences, Winter 2026
# **Authors:** Manoj Kumar Reddy Katta · Ankith Mandalmane Chandregowda
# **Project phase:** Phase 2, proposal and code implementation
#
# ### What this notebook does
# 1. Loads the **N-BaIoT** dataset: real traffic from 9 commercial IoT devices infected by the Mirai and BASHLITE botnets.
# 2. Keeps only the **attack classes shared by every device**. This means benign traffic plus the 5 BASHLITE attacks, because two devices have no Mirai traffic.
# 3. Turns the traffic stream into **windows of 10 consecutive records × 115 features**. Each window is a small 2-D "traffic image".
# 4. Runs **leave-one-device-out (LODO)** evaluation. For each of the 9 devices: train on 7 devices, validate and calibrate on 1 other device, then test on the held-out device. The model never sees the held-out device during training.
# 5. Compares three models:
#    * **Temporal CNN**: a 1-D dilated convolutional network over the time axis of each window. This is the main model.
#    * **LightGBM**: a gradient-boosted decision-tree classifier and the tree-based baseline.
#    * **MobileNetV2 (transfer learning)**: an ImageNet-pretrained CNN fine-tuned on the windows rendered as 96×96 images.
# 6. Reports the headline metric, **attack recall at a fixed 1% false-positive rate**. The threshold is chosen on the validation device, not the test device. The notebook also produces confusion matrices, classification reports, accuracy and loss curves, ROC curves, Grad-CAM, feature importance and an error analysis.
#
# All figures are saved to `outputs/figures/`, all tables to `outputs/tables/`, and the deployable models (used by the Streamlit front end) to `models/`.
#
# **Running on Kaggle:** add the dataset `mkashifn/nbaiot-dataset` via *Add Input*, turn on the **GPU T4** accelerator, and turn **Internet on**. Internet is only needed to download the ImageNet weights for MobileNetV2. Then *Run All*.

# %% [markdown]
# ## 1. Setup and configuration
# Every tunable setting lives in `CFG`. Seeds are fixed so the run is reproducible. Environment variables are only used by the repository's smoke test (`SMOKE=1`), which runs the full pipeline on a tiny synthetic dataset.

# %%
import os, re, glob, json, time, random, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use(os.environ.get("MPLBACKEND", matplotlib.get_backend()))
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, roc_curve, roc_auc_score,
                             f1_score, accuracy_score)
from sklearn.utils.class_weight import compute_class_weight
import joblib

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

SMOKE = os.environ.get("SMOKE", "0") == "1"   # tiny, fast run used only for automated testing

CFG = {
    "seed": 42,
    # ---- data ----
    "data_dir": os.environ.get("DATA_DIR", ""),        # auto-detected on Kaggle if empty
    "include_mirai": False,      # Mirai is missing for 2 devices -> excluded to keep classes shared
    "window": 10,                # consecutive records per window (time axis of the "traffic image")
    "stride": 5,                 # step between window starts
    "max_rows_per_file": 40_000 if not SMOKE else 400,
    "max_windows_per_file": 1_500 if not SMOKE else 60,
    # ---- evaluation ----
    "target_fpr": 0.01,          # operating point: 1% false alarms on benign traffic
    # ---- temporal CNN ----
    "cnn_epochs": 25 if not SMOKE else 2,
    "cnn_batch": 256,
    "cnn_lr": 1e-3,
    # ---- LightGBM ----
    "lgbm_estimators": 600 if not SMOKE else 30,
    # ---- transfer learning (MobileNetV2) ----
    "run_transfer": True,
    "tl_img": 96 if not SMOKE else 32,
    "tl_epochs_frozen": 3 if not SMOKE else 1,
    "tl_epochs_finetune": 2 if not SMOKE else 1,
    "tl_batch": 128,
    "tl_folds": "all",           # "all" or a list of device ids, e.g. [1, 5, 9] to save GPU time
    # ---- output ----
    "out_dir": os.environ.get("OUTPUT_DIR", "."),
}

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); tf.random.set_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
set_seed(CFG["seed"])

OUT = Path(CFG["out_dir"])
FIG = OUT / "outputs" / "figures"; TAB = OUT / "outputs" / "tables"; MOD = OUT / "models"
for p in (FIG, TAB, MOD):
    p.mkdir(parents=True, exist_ok=True)

print("TensorFlow", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU") or "none")
print("Smoke mode:", SMOKE)

# %% [markdown]
# **Plot style.** One fixed colour per model, used in every figure. Grids are light so the data stands out.

# %%
MODEL_COLORS = {"Temporal CNN": "#257de0", "LightGBM": "#f47230", "MobileNetV2 (TL)": "#00b894"}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "text.color": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 10,
    "lines.linewidth": 2,
})

def savefig(fig, name):
    path = FIG / name
    fig.savefig(path)
    print("saved", path)
    plt.show()
    plt.close(fig)

# %% [markdown]
# ## 2. Dataset loading
# **N-BaIoT** (Meidan et al., 2018; UCI ML Repository #442) has 7,062,606 records with 115 numeric features. Each record summarises recent traffic statistics (packet sizes, counts, jitter, inter-stream covariance) computed over 5 damped time windows (λ = 5, 3, 1, 0.1, 0.01).
#
# The loader supports both common layouts:
# * **Kaggle** (`mkashifn/nbaiot-dataset`): flat files such as `1.benign.csv`, `1.gafgyt.combo.csv`, `1.mirai.ack.csv`.
# * **UCI**: one folder per device, with `benign_traffic.csv`, `gafgyt_attacks/combo.csv` and `mirai_attacks/ack.csv` (after extracting the `.rar` archives).

# %%
DEVICE_NAMES = {
    1: "Danmini_Doorbell", 2: "Ecobee_Thermostat", 3: "Ennio_Doorbell",
    4: "Philips_B120N10_Baby_Monitor", 5: "Provision_PT_737E_Security_Camera",
    6: "Provision_PT_838_Security_Camera", 7: "Samsung_SNH_1011_N_Webcam",
    8: "SimpleHome_XCS7_1002_WHT_Security_Camera", 9: "SimpleHome_XCS7_1003_WHT_Security_Camera",
}
NAME_TO_ID = {v.lower(): k for k, v in DEVICE_NAMES.items()}
SHORT = {1: "Danmini doorbell", 2: "Ecobee thermostat", 3: "Ennio doorbell", 4: "Philips baby mon.",
         5: "Provision 737E cam", 6: "Provision 838 cam", 7: "Samsung webcam",
         8: "SimpleHome 1002 cam", 9: "SimpleHome 1003 cam"}

def find_data_dir(cfg_dir):
    if cfg_dir and Path(cfg_dir).exists():
        return Path(cfg_dir)
    for root in ["/kaggle/input", "data", "../data"]:
        hits = glob.glob(f"{root}/**/1.benign.csv", recursive=True) + \
               glob.glob(f"{root}/**/benign_traffic.csv", recursive=True)
        if hits:
            p = Path(hits[0]).parent
            return p.parent if p.name.lower() in NAME_TO_ID else p
    raise FileNotFoundError("N-BaIoT not found. Add the Kaggle dataset 'mkashifn/nbaiot-dataset' "
                            "or set CFG['data_dir'] to the folder that holds the CSV files.")

def index_files(data_dir):
    """Return a DataFrame with one row per CSV: device id, class label, path."""
    rows = []
    flat = re.compile(r"^(\d+)\.(benign|gafgyt|mirai)(?:\.([a-z_]+))?\.csv$", re.I)
    for f in glob.glob(str(data_dir / "**" / "*.csv"), recursive=True):
        name = Path(f).name
        m = flat.match(name)
        if m:                                   # Kaggle layout
            dev, bot, atk = int(m.group(1)), m.group(2).lower(), (m.group(3) or "").lower()
            label = "benign" if bot == "benign" else f"{bot}_{atk}"
            rows.append((dev, label, f)); continue
        parts = [p.lower() for p in Path(f).parts]   # UCI layout
        dev = next((NAME_TO_ID[p] for p in parts if p in NAME_TO_ID), None)
        if dev is None:
            continue
        if name.lower() == "benign_traffic.csv":
            rows.append((dev, "benign", f))
        elif "gafgyt_attacks" in parts or "mirai_attacks" in parts:
            bot = "gafgyt" if "gafgyt_attacks" in parts else "mirai"
            rows.append((dev, f"{bot}_{Path(f).stem.lower()}", f))
    return pd.DataFrame(rows, columns=["device", "label", "path"]).sort_values(["device", "label"])

DATA_DIR = find_data_dir(CFG["data_dir"])
files = index_files(DATA_DIR)
print("Data folder:", DATA_DIR)
print(f"{len(files)} CSV files across {files.device.nunique()} devices")
files.pivot_table(index="label", columns="device", values="path", aggfunc="count").fillna(0).astype(int)

# %% [markdown]
# ### 2.1 Shared attack classes
# A model cannot be fairly tested on a class it never learned. So we keep only the labels that exist for **every** device. The intersection is computed from the files themselves, not hard-coded.

# %%
per_device = files.groupby("device")["label"].apply(set)
shared = set.intersection(*per_device.tolist())
if not CFG["include_mirai"]:
    shared = {c for c in shared if not c.startswith("mirai")}
CLASSES = ["benign"] + sorted(c for c in shared if c != "benign")
CLS2IDX = {c: i for i, c in enumerate(CLASSES)}
DEVICES = sorted(files.device.unique())
dropped = sorted(set(files.label) - set(CLASSES))
print("Shared classes used:", CLASSES)
print("Dropped (not present on every device or excluded):", dropped)
files = files[files.label.isin(CLASSES)].reset_index(drop=True)

# %% [markdown]
# ## 3. Preprocessing: windowing, cleaning and normalisation
# * **Windowing ("resizing")**: every input gets the same fixed shape, `window × 115` (10 × 115). Windows are cut from consecutive records **inside one device and one class file**, so no window ever mixes devices or labels.
# * **Cleaning**: any `NaN` or `±inf` value is replaced with 0.
# * **Normalisation**: the features are heavy-tailed (variances can reach 10⁹). We apply a signed log transform `sign(x)·log(1+|x|)` and then z-score scaling. The scaler is fit **only on the training devices** of each fold, so no statistics leak from the held-out device.

# %%
def read_windows(path, T, stride, max_rows, max_windows, rng):
    df = pd.read_csv(path, nrows=max_rows)
    X = np.nan_to_num(df.to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if len(X) < T:
        return None, list(df.columns), len(df)
    starts = np.arange(0, len(X) - T + 1, stride)
    if len(starts) > max_windows:
        starts = np.sort(rng.choice(starts, max_windows, replace=False))
    W = sliding_window_view(X, T, axis=0)[starts]          # (n, F, T)
    return np.ascontiguousarray(W.transpose(0, 2, 1)), list(df.columns), len(df)   # (n, T, F)

rng = np.random.default_rng(CFG["seed"])
Xs, ys, ds, raw_counts = [], [], [], []
FEATURES = None
t0 = time.time()
for r in files.itertuples():
    W, cols, n_rows = read_windows(r.path, CFG["window"], CFG["stride"],
                                   CFG["max_rows_per_file"], CFG["max_windows_per_file"], rng)
    if FEATURES is None:
        FEATURES = cols
    if W is None:
        continue
    assert cols == FEATURES, f"column mismatch in {r.path}"
    Xs.append(W); ys.append(np.full(len(W), CLS2IDX[r.label])); ds.append(np.full(len(W), r.device))
    raw_counts.append((r.device, r.label, n_rows, len(W)))

X = np.concatenate(Xs); y = np.concatenate(ys).astype(np.int64); dev = np.concatenate(ds).astype(np.int64)
del Xs, ys, ds
X = np.sign(X) * np.log1p(np.abs(X))   # signed log transform (stateless, so no leakage)
X = X.astype(np.float32)
T, F = X.shape[1], X.shape[2]
print(f"Windows: {X.shape}  ({time.time()-t0:.1f}s)  | features: {F} | classes: {len(CLASSES)}")

counts = pd.DataFrame(raw_counts, columns=["device", "label", "rows_read", "windows"])
counts.to_csv(TAB / "dataset_windows_per_device_class.csv", index=False)
counts.pivot_table(index="label", columns="device", values="windows", aggfunc="sum")

# %% [markdown]
# ### 3.1 Class distribution
# The table above and the figure below show how many windows each device contributes per class. Benign traffic is the minority class on several devices, so we use **class weights** during training.

# %%
pv = counts.pivot_table(index="device", columns="label", values="windows", aggfunc="sum").reindex(columns=CLASSES).fillna(0)
fig, ax = plt.subplots(figsize=(10, 4.2))
im = ax.imshow(pv.values, cmap="Blues", aspect="auto")
ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=20)
ax.set_yticks(range(len(pv)), [f"{d} · {SHORT.get(d, d)}" for d in pv.index])
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]):
        v = int(pv.values[i, j]); ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=8,
                                          color="white" if v > pv.values.max() * 0.6 else "#191919")
ax.grid(False); ax.set_title("Windows per device and class (after sampling)")
fig.colorbar(im, ax=ax, shrink=0.8, label="windows")
savefig(fig, "fig01_class_distribution.png")

tot = pd.Series(y).map(dict(enumerate(CLASSES))).value_counts().reindex(CLASSES)
display_df = pd.DataFrame({"windows": tot, "share_%": (100 * tot / tot.sum()).round(1)})
display_df.to_csv(TAB / "class_distribution.csv"); display_df

# %% [markdown]
# ### 3.2 What a "traffic image" looks like
# Each window is a 10 × 115 matrix (rows = time, columns = features). Below is one example window per class from device 1, after the log transform. Attack traffic has visibly different texture, and this is what the CNN learns to recognise.

# %%
fig, axes = plt.subplots(len(CLASSES), 1, figsize=(11, 1.25 * len(CLASSES)), sharex=True)
for ax, c in zip(np.atleast_1d(axes), CLASSES):
    idx = np.where((y == CLS2IDX[c]) & (dev == DEVICES[0]))[0]
    if len(idx):
        ax.imshow(X[idx[len(idx) // 2]], aspect="auto", cmap="Blues")
    ax.set_ylabel(c, rotation=0, ha="right", va="center", fontsize=9); ax.set_yticks([]); ax.grid(False)
np.atleast_1d(axes)[-1].set_xlabel("feature index (115 traffic statistics)")
fig.suptitle(f"One {T}×{F} window per class (device {DEVICES[0]}, log-scaled)", y=1.0)
savefig(fig, "fig02_traffic_images.png")

# %% [markdown]
# ## 4. Train / validation / test split: leave-one-device-out
# For a held-out **test device** *d*, the **validation device** is the next device in the cycle (d+1, wrapping 9 → 1). All other devices are used for **training**.
#
# | role | used for |
# |---|---|
# | train (7 devices) | fitting the model and the scaler |
# | validation (1 device) | early stopping, and choosing the 1%-FPR alarm threshold |
# | test (1 unseen device) | final metrics only |
#
# Because validation is also a device the model has not trained on, the threshold is calibrated under the same "new device" shift we test for.

# %%
def lodo_split(test_dev):
    val_dev = DEVICES[(DEVICES.index(test_dev) + 1) % len(DEVICES)]
    tr = (dev != test_dev) & (dev != val_dev)
    return np.where(tr)[0], np.where(dev == val_dev)[0], np.where(dev == test_dev)[0], val_dev

def fit_scaler(idx):
    sc = StandardScaler().fit(X[idx].reshape(-1, F))
    sc.scale_[sc.scale_ < 1e-6] = 1.0       # constant features: avoid divide-by-zero
    return sc

def transform(sc, idx):
    return ((X[idx] - sc.mean_.astype(np.float32)) / sc.scale_.astype(np.float32)).astype(np.float32)

for d in DEVICES:
    tr, va, te, vd = lodo_split(d)
    print(f"test={d} val={vd}  train={len(tr):,}  val={len(va):,}  test={len(te):,}")

# %% [markdown]
# ## 5. Data augmentation
# Augmentation for traffic windows has to keep the statistics realistic, so we use three light, label-preserving perturbations. They are applied **on the fly to training batches only**:
# * **Gaussian jitter** (σ = 0.05 in z-score units) simulates measurement noise.
# * **Per-feature amplitude scaling** (×0.9–1.1) simulates devices with slightly different traffic volumes. This targets device shift directly.
# * **Time masking**: one random time step is zeroed with probability 0.3, which simulates a dropped record.

# %%
def augment(x, yb):
    x = x * tf.random.uniform([tf.shape(x)[0], 1, F], 0.9, 1.1)
    x = x + tf.random.normal(tf.shape(x), stddev=0.05)
    t = tf.random.uniform([tf.shape(x)[0]], 0, T, dtype=tf.int32)
    mask = 1.0 - tf.one_hot(t, T)[:, :, None] * tf.cast(tf.random.uniform([tf.shape(x)[0], 1, 1]) < 0.3, tf.float32)
    return x * mask, yb

def make_ds(Xa, ya, batch, train):
    ds_ = tf.data.Dataset.from_tensor_slices((Xa, ya))
    if train:
        ds_ = ds_.shuffle(min(len(Xa), 50_000), seed=CFG["seed"]).batch(batch).map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds_ = ds_.batch(batch)
    return ds_.prefetch(tf.data.AUTOTUNE)

def class_weights(ya):
    present = np.unique(ya)
    w = compute_class_weight("balanced", classes=present, y=ya)
    return {int(c): float(v) for c, v in zip(present, w)}

# %% [markdown]
# ## 6. Models
# ### 6.1 Temporal CNN (main model)
# A small **temporal convolutional network**. Three 1-D convolutions slide along the time axis, and their dilations (1, 2, 4) let the last layer see the whole 10-step window. Each convolution is followed by batch normalisation and ReLU. Global average pooling and a dropout-regularised dense head output softmax probabilities over the shared classes. The layer `last_conv` is used later for Grad-CAM.

# %%
def build_temporal_cnn(n_classes):
    inp = keras.Input((T, F), name="window")
    x = inp
    for i, (filters, dil) in enumerate([(64, 1), (64, 2), (128, 4)]):
        x = layers.Conv1D(filters, 3, padding="same", dilation_rate=dil,
                          name="last_conv" if i == 2 else f"conv{i+1}")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(n_classes, activation="softmax", name="probs")(x)
    m = keras.Model(inp, out, name="temporal_cnn")
    m.compile(optimizer=keras.optimizers.Adam(CFG["cnn_lr"]),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m

build_temporal_cnn(len(CLASSES)).summary()

# %% [markdown]
# ### 6.2 LightGBM (tree-based baseline)
# Trees need flat feature vectors. Each window is summarised by its **last record, its mean and its standard deviation over time** (3 × 115 = 345 features), so the trees see the same temporal context as the CNN. LightGBM uses balanced class weights and stops early on the validation device. If `lightgbm` is not installed, scikit-learn's `HistGradientBoostingClassifier` is used instead.

# %%
def tabular(Xw):
    return np.concatenate([Xw[:, -1, :], Xw.mean(1), Xw.std(1)], axis=1)

TAB_FEATURES = [f"last_{f}" for f in FEATURES] + [f"mean_{f}" for f in FEATURES] + [f"std_{f}" for f in FEATURES]

try:
    import lightgbm as lgb
    HAVE_LGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAVE_LGB = False

def fit_tree(Xtr, ytr, Xva, yva):
    if HAVE_LGB:
        m = lgb.LGBMClassifier(n_estimators=CFG["lgbm_estimators"], learning_rate=0.05, num_leaves=63,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
                               class_weight="balanced", random_state=CFG["seed"], n_jobs=-1, verbose=-1)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    else:
        m = HistGradientBoostingClassifier(max_iter=CFG["lgbm_estimators"], learning_rate=0.05,
                                           class_weight="balanced", random_state=CFG["seed"])
        m.fit(Xtr, ytr)
    return m

def tree_proba(m, Xt):
    """predict_proba aligned to all CLASSES even if a class was absent in training."""
    p = m.predict_proba(Xt); full = np.zeros((len(Xt), len(CLASSES)), np.float32)
    full[:, m.classes_.astype(int)] = p
    return full

# %% [markdown]
# ### 6.3 MobileNetV2 transfer learning (course requirement)
# The 10 × 115 window is treated as a single-channel image. It is **resized** to 96 × 96, scaled to [-1, 1] (the range MobileNetV2 expects) and repeated to 3 channels. The ImageNet-pretrained backbone is first **frozen** while the new head trains, then its top 30 layers are **fine-tuned** at a 10× lower learning rate. Can generic visual features transfer to traffic patterns? That is research question RQ4.

# %%
TL_WEIGHTS_OK = None

def build_mobilenet(n_classes):
    global TL_WEIGHTS_OK
    S = CFG["tl_img"]
    inp = keras.Input((T, F), name="window")
    x = layers.Reshape((T, F, 1))(inp)
    x = layers.Resizing(S, S, interpolation="bilinear")(x)
    x = layers.Lambda(lambda z: tf.clip_by_value(z / 3.0, -1.0, 1.0))(x)    # z-scores -> [-1, 1]
    x = layers.Concatenate()([x, x, x])
    try:
        base = keras.applications.MobileNetV2(input_shape=(S, S, 3), include_top=False, weights="imagenet")
        TL_WEIGHTS_OK = True
    except Exception as e:   # no internet -> random init, flagged in the results
        print("ImageNet weights unavailable, using random init:", type(e).__name__)
        base = keras.applications.MobileNetV2(input_shape=(S, S, 3), include_top=False, weights=None)
        TL_WEIGHTS_OK = False
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    m = keras.Model(inp, out, name="mobilenetv2_tl")
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m, base

def fit_mobilenet(Xtr, ytr, Xva, yva, cw):
    m, base = build_mobilenet(len(CLASSES))
    dtr, dva = make_ds(Xtr, ytr, CFG["tl_batch"], True), make_ds(Xva, yva, CFG["tl_batch"], False)
    h1 = m.fit(dtr, validation_data=dva, epochs=CFG["tl_epochs_frozen"], class_weight=cw, verbose=0)
    base.trainable = True
    for l in base.layers[:-30]:
        l.trainable = False
    m.compile(optimizer=keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = m.fit(dtr, validation_data=dva, epochs=CFG["tl_epochs_finetune"], class_weight=cw, verbose=0)
    hist = {k: h1.history[k] + h2.history[k] for k in h1.history}
    return m, hist

# %% [markdown]
# ## 7. Evaluation metrics
# * **Attack score** = 1 − P(benign). An alarm fires when the score exceeds a threshold τ.
# * **τ is chosen on the validation device** so that only 1% of its benign windows raise an alarm.
# * On the unseen test device we report:
#   * **Recall @ 1% FPR (calibrated)**: the share of attack windows caught with the validation-chosen τ. This is the headline number.
#   * **Achieved FPR**: the actual false-alarm rate on the test device's benign traffic. Does the 1% target survive the device shift?
#   * **Oracle recall @ 1% FPR**: the best recall possible if τ could be tuned on the test device itself. This is an upper bound that shows how much is lost to calibration shift.
#   * **ROC-AUC**, **macro-F1** and **accuracy** of the multi-class (arg-max) prediction.

# %%
def threshold_at_fpr(benign_scores, fpr):
    return float(np.quantile(benign_scores, 1.0 - fpr, method="higher")) if len(benign_scores) else 0.5

def oracle_recall_at_fpr(yb, s, fpr):
    if yb.min() == yb.max():
        return np.nan
    f, t, _ = roc_curve(yb, s)
    return float(t[f <= fpr].max()) if np.any(f <= fpr) else 0.0

def evaluate(model_name, test_dev, P_val, y_val, P_te, y_te):
    s_val, s_te = 1 - P_val[:, 0], 1 - P_te[:, 0]
    tau = threshold_at_fpr(s_val[y_val == 0], CFG["target_fpr"])
    yb = (y_te != 0).astype(int)
    alarm = s_te > tau
    pred = P_te.argmax(1)
    row = {
        "model": model_name, "test_device": test_dev, "device_name": SHORT.get(test_dev, test_dev),
        "threshold": tau,
        "recall_at_1pct_fpr": float(alarm[yb == 1].mean()) if yb.sum() else np.nan,
        "achieved_fpr": float(alarm[yb == 0].mean()) if (yb == 0).sum() else np.nan,
        "oracle_recall_at_1pct_fpr": oracle_recall_at_fpr(yb, s_te, CFG["target_fpr"]),
        "roc_auc": float(roc_auc_score(yb, s_te)) if 0 < yb.sum() < len(yb) else np.nan,
        "macro_f1": float(f1_score(y_te, pred, average="macro", labels=range(len(CLASSES)), zero_division=0)),
        "accuracy": float(accuracy_score(y_te, pred)),
    }
    for c in CLASSES[1:]:   # per-attack-family detection rate at the calibrated threshold
        msk = y_te == CLS2IDX[c]
        row[f"recall_{c}"] = float(alarm[msk].mean()) if msk.any() else np.nan
    return row, pred, s_te, alarm

# %% [markdown]
# ## 8. Training: the leave-one-device-out loop
# For each of the 9 held-out devices we fit the scaler, then train and evaluate all three models. Predictions are stored so we can build pooled confusion matrices, ROC curves and the error analysis afterwards.

# %%
results, histories = [], {"Temporal CNN": {}, "MobileNetV2 (TL)": {}}
store = {m: {"y": [], "pred": [], "score": [], "alarm": [], "dev": []} for m in MODEL_COLORS}
tl_folds = DEVICES if CFG["tl_folds"] == "all" else [d for d in CFG["tl_folds"] if d in DEVICES]
cnn_by_fold = {}

def record(name, d, P_va, yva, P_te, yte):
    row, pred, s, alarm = evaluate(name, d, P_va, yva, P_te, yte)
    results.append(row)
    for k, v in zip(["y", "pred", "score", "alarm", "dev"], [yte, pred, s, alarm, np.full(len(yte), d)]):
        store[name][k].append(v)
    return row

t_all = time.time()
for d in DEVICES:
    t0 = time.time()
    tr, va, te, vd = lodo_split(d)
    sc = fit_scaler(tr)
    Xtr, Xva, Xte = transform(sc, tr), transform(sc, va), transform(sc, te)
    ytr, yva, yte = y[tr], y[va], y[te]
    cw = class_weights(ytr)

    # --- Temporal CNN ---
    set_seed(CFG["seed"]); keras.backend.clear_session()
    cnn = build_temporal_cnn(len(CLASSES))
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    h = cnn.fit(make_ds(Xtr, ytr, CFG["cnn_batch"], True), validation_data=make_ds(Xva, yva, 1024, False),
                epochs=CFG["cnn_epochs"], class_weight=cw, callbacks=[es], verbose=0)
    histories["Temporal CNN"][d] = h.history
    r1 = record("Temporal CNN", d, cnn.predict(Xva, 2048, verbose=0), yva, cnn.predict(Xte, 2048, verbose=0), yte)
    cnn_by_fold[d] = (cnn, Xte, yte)

    # --- LightGBM ---
    tree = fit_tree(tabular(Xtr), ytr, tabular(Xva), yva)
    r2 = record("LightGBM", d, tree_proba(tree, tabular(Xva)), yva, tree_proba(tree, tabular(Xte)), yte)

    # --- MobileNetV2 transfer learning ---
    msg = ""
    if CFG["run_transfer"] and d in tl_folds:
        set_seed(CFG["seed"]); keras.backend.clear_session()
        tl, th = fit_mobilenet(Xtr, ytr, Xva, yva, cw)
        histories["MobileNetV2 (TL)"][d] = th
        r3 = record("MobileNetV2 (TL)", d, tl.predict(Xva, 512, verbose=0), yva, tl.predict(Xte, 512, verbose=0), yte)
        msg = f" | TL {r3['recall_at_1pct_fpr']:.3f}"
        del tl
    print(f"[test dev {d} {SHORT.get(d,'')}] recall@1%FPR  CNN {r1['recall_at_1pct_fpr']:.3f} | "
          f"LGBM {r2['recall_at_1pct_fpr']:.3f}{msg}   ({time.time()-t0:.0f}s)")

print(f"LODO finished in {(time.time()-t_all)/60:.1f} min. ImageNet weights loaded: {TL_WEIGHTS_OK}")
res = pd.DataFrame(results)
res.to_csv(TAB / "results_per_fold.csv", index=False)
for m in store:
    for k in store[m]:
        store[m][k] = np.concatenate(store[m][k]) if store[m][k] else np.array([])

# %% [markdown]
# ## 9. Results
# ### 9.1 Model comparison table
# Mean ± standard deviation over the held-out devices. Higher is better for everything except achieved FPR, where closer to the 1% target is better.

# %%
metrics = ["recall_at_1pct_fpr", "achieved_fpr", "oracle_recall_at_1pct_fpr", "roc_auc", "macro_f1", "accuracy"]
summary = res.groupby("model")[metrics].agg(["mean", "std"])
pretty = pd.DataFrame({m: summary[(m, "mean")].map("{:.3f}".format) + " ± " + summary[(m, "std")].fillna(0).map("{:.3f}".format)
                       for m in metrics}).reindex([m for m in MODEL_COLORS if m in summary.index])
pretty["folds"] = res.groupby("model").size()
pretty.to_csv(TAB / "model_comparison.csv")
try:
    md = pretty.to_markdown()
except ImportError:          # 'tabulate' not installed
    md = pretty.to_string()
(TAB / "model_comparison.md").write_text(md)
pretty

# %%
per_dev = res.pivot_table(index=["test_device", "device_name"], columns="model", values="recall_at_1pct_fpr")
per_dev = per_dev[[m for m in MODEL_COLORS if m in per_dev.columns]].round(3)
per_dev.to_csv(TAB / "recall_at_1pct_fpr_per_device.csv"); per_dev

# %% [markdown]
# ### 9.2 Recall at 1% FPR per held-out device
# This is the headline figure. Each group of bars is one unseen device.

# %%
models_run = [m for m in MODEL_COLORS if m in res.model.unique()]
fig, ax = plt.subplots(figsize=(11, 4.2))
w = 0.8 / len(models_run); xs = np.arange(len(DEVICES))
for i, m in enumerate(models_run):
    v = res[res.model == m].set_index("test_device").reindex(DEVICES)["recall_at_1pct_fpr"]
    ax.bar(xs + (i - (len(models_run) - 1) / 2) * w, v.values, w * 0.92, color=MODEL_COLORS[m], label=m, zorder=3)
ax.set_xticks(xs, [f"{d}\n{SHORT.get(d,'')}" for d in DEVICES], fontsize=8)
ax.set_ylim(0, 1.05); ax.set_ylabel("attack recall at 1% FPR")
ax.set_title("Detection on devices excluded from training (threshold set on validation device)")
ax.legend(frameon=False, ncol=len(models_run), loc="lower right")
savefig(fig, "fig07_recall_at_1pct_fpr_per_device.png")

# %% [markdown]
# ### 9.3 Does the 1% false-alarm target hold on a new device?
# Points above the dashed line mean the threshold chosen on the validation device produced **more** false alarms than intended on the unseen device. This is research question RQ3.

# %%
fig, ax = plt.subplots(figsize=(11, 3.8))
for i, m in enumerate(models_run):
    v = res[res.model == m].set_index("test_device").reindex(DEVICES)["achieved_fpr"]
    ax.plot(xs, v.values * 100, "o-", color=MODEL_COLORS[m], label=m, markersize=7)
ax.axhline(CFG["target_fpr"] * 100, ls="--", color="#666666", lw=1.2)
ax.text(len(DEVICES) - 0.5, CFG["target_fpr"] * 100, " target 1%", va="bottom", ha="right", color="#666666", fontsize=8)
ax.set_xticks(xs, [str(d) for d in DEVICES]); ax.set_xlabel("held-out device")
ax.set_ylabel("achieved FPR on test device (%)"); ax.set_yscale("symlog", linthresh=1)
ax.set_ylim(bottom=0)
ax.legend(frameon=False); ax.set_title("False-positive rate achieved on the unseen device")
savefig(fig, "fig08_fpr_calibration.png")

# %% [markdown]
# ### 9.4 Accuracy and loss curves
# Training and validation curves for every fold. The validation curve comes from a device the model did not train on. A widening gap means the model is fitting device-specific traffic patterns.

# %%
def plot_curves(name, metric, fname):
    H = histories[name]
    if not H:
        return
    n = len(H); cols = min(3, n); rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.6 * rows), squeeze=False)
    for ax, (d, h) in zip(axes.flat, H.items()):
        ax.plot(h[metric], color=MODEL_COLORS[name], label="train")
        ax.plot(h["val_" + metric], color="#666666", ls="--", label="validation device")
        ax.set_title(f"test device {d}", fontsize=9); ax.set_xlabel("epoch", fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{name}: {metric} per epoch", y=1.01)
    fig.tight_layout(); savefig(fig, fname)

plot_curves("Temporal CNN", "loss", "fig03a_cnn_loss_curves.png")
plot_curves("Temporal CNN", "accuracy", "fig03b_cnn_accuracy_curves.png")
plot_curves("MobileNetV2 (TL)", "loss", "fig04a_mobilenet_loss_curves.png")
plot_curves("MobileNetV2 (TL)", "accuracy", "fig04b_mobilenet_accuracy_curves.png")

# %% [markdown]
# ### 9.5 Confusion matrices and classification reports
# These are pooled over all held-out devices and use the multi-class arg-max prediction. Rows are normalised, so the diagonal shows each class's recall.

# %%
fig, axes = plt.subplots(1, len(models_run), figsize=(5.2 * len(models_run), 4.6), squeeze=False)
for ax, m in zip(axes[0], models_run):
    cm = confusion_matrix(store[m]["y"], store[m]["pred"], labels=range(len(CLASSES)), normalize="true")
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > 0.6 else "#191919")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(CLASSES)), CLASSES, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.grid(False); ax.set_title(m)
    pd.DataFrame(confusion_matrix(store[m]["y"], store[m]["pred"], labels=range(len(CLASSES))),
                 index=CLASSES, columns=CLASSES).to_csv(TAB / f"confusion_matrix_{m.split()[0].lower()}.csv")
fig.suptitle("Confusion matrices pooled over all unseen devices (row-normalised)")
fig.tight_layout(); savefig(fig, "fig05_confusion_matrices.png")

for m in models_run:
    rep = classification_report(store[m]["y"], store[m]["pred"], labels=range(len(CLASSES)),
                                target_names=CLASSES, digits=3, zero_division=0)
    (TAB / f"classification_report_{m.split()[0].lower()}.txt").write_text(rep)
    print(f"===== {m} =====\n{rep}")

# %% [markdown]
# ### 9.6 ROC curves (benign vs. attack)
# The x-axis is logarithmic so the low-FPR region that matters in operations is visible. The dotted line marks the 1% operating point.

# %%
fig, ax = plt.subplots(figsize=(6.5, 5))
for m in models_run:
    yb = (store[m]["y"] != 0).astype(int)
    if 0 < yb.sum() < len(yb):
        f, t, _ = roc_curve(yb, store[m]["score"])
        ax.plot(np.clip(f, 1e-4, 1), t, color=MODEL_COLORS[m], label=f"{m} (AUC {roc_auc_score(yb, store[m]['score']):.3f})")
ax.axvline(CFG["target_fpr"], ls=":", color="#666666", lw=1.2)
ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(0, 1.02)
ax.set_xlabel("false-positive rate (log scale)"); ax.set_ylabel("true-positive rate (attack recall)")
ax.set_title("Pooled ROC over unseen devices"); ax.legend(frameon=False, loc="lower right", fontsize=8)
savefig(fig, "fig06_roc_curves.png")

# %% [markdown]
# ### 9.7 Error analysis: which attacks are missed on which device?
# Cell = **miss rate** (1 − detection recall at the calibrated threshold) for one attack family on one unseen device. Darker cells show where cross-device generalisation breaks down.

# %%
fam_cols = [f"recall_{c}" for c in CLASSES[1:]]
fig, axes = plt.subplots(1, len(models_run), figsize=(4.6 * len(models_run), 4.2), squeeze=False)
for ax, m in zip(axes[0], models_run):
    mm = 1 - res[res.model == m].set_index("test_device").reindex(DEVICES)[fam_cols].values
    ax.imshow(mm, cmap="Blues", vmin=0, vmax=max(0.05, np.nanmax(mm)), aspect="auto")
    for i in range(mm.shape[0]):
        for j in range(mm.shape[1]):
            ax.text(j, i, f"{mm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if mm[i, j] > 0.6 * np.nanmax(mm) and np.nanmax(mm) > 0 else "#191919")
    ax.set_xticks(range(len(fam_cols)), [c.replace("gafgyt_", "") for c in CLASSES[1:]], fontsize=8)
    ax.set_yticks(range(len(DEVICES)), [str(d) for d in DEVICES], fontsize=8)
    ax.set_xlabel("attack family"); ax.set_ylabel("held-out device"); ax.grid(False); ax.set_title(m)
fig.suptitle("Miss rate at the 1%-FPR threshold (lower is better)")
fig.tight_layout(); savefig(fig, "fig11_error_analysis_miss_rate.png")

worst = res.sort_values("recall_at_1pct_fpr")[["model", "test_device", "device_name", "recall_at_1pct_fpr", "achieved_fpr"]].head(6)
worst.to_csv(TAB / "hardest_folds.csv", index=False); worst

# %% [markdown]
# ### 9.8 Grad-CAM for the temporal CNN
# Grad-CAM (Selvaraju et al., 2017) weights the last convolutional feature maps by the gradient of the class score. Here the feature maps are 1-D, so the heat-map shows **which time steps** of the window drove the decision. Input-gradient saliency is averaged over time to show **which of the 115 traffic statistics** mattered most. The figures use the fold with the lowest CNN recall, where the explanation is most informative.

# %%
def grad_cam_1d(model, Xb, cls):
    gm = keras.Model(model.inputs, [model.get_layer("last_conv").output, model.output])
    with tf.GradientTape() as tape:
        conv, pred = gm(Xb, training=False)
        score = pred[:, cls]
    g = tape.gradient(score, conv)                       # (n, T, ch)
    wts = tf.reduce_mean(g, axis=1, keepdims=True)       # channel weights
    cam = tf.nn.relu(tf.reduce_sum(wts * conv, axis=-1)).numpy()
    return cam / (cam.max(1, keepdims=True) + 1e-8)

def input_saliency(model, Xb, cls):
    xb = tf.convert_to_tensor(Xb)
    with tf.GradientTape() as tape:
        tape.watch(xb); s = model(xb, training=False)[:, cls]
    return np.abs(tape.gradient(s, xb).numpy()).mean(axis=(0, 1))

cnn_rows = res[res.model == "Temporal CNN"].sort_values("recall_at_1pct_fpr")
gd = int(cnn_rows.iloc[0].test_device)
gmodel, gX, gy = cnn_by_fold[gd]
fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1, 1.3]})
cams = []
for c in range(len(CLASSES)):
    idx = np.where(gy == c)[0][:256]
    cams.append(grad_cam_1d(gmodel, gX[idx], c).mean(0) if len(idx) else np.zeros(T))
axes[0].imshow(np.array(cams), cmap="Blues", aspect="auto", vmin=0, vmax=1)
axes[0].set_yticks(range(len(CLASSES)), CLASSES, fontsize=8); axes[0].set_xlabel("time step in window (0 = oldest)")
axes[0].set_title(f"Grad-CAM over time (test device {gd})"); axes[0].grid(False)
idx = np.where(gy != 0)[0][:512]
sal = np.mean([input_saliency(gmodel, gX[idx[gy[idx] == c]], c) for c in range(1, len(CLASSES)) if np.any(gy[idx] == c)], axis=0)
top = np.argsort(sal)[-15:]
axes[1].barh(range(len(top)), sal[top], color=MODEL_COLORS["Temporal CNN"], zorder=3)
axes[1].set_yticks(range(len(top)), [FEATURES[i] for i in top], fontsize=7)
axes[1].set_xlabel("mean |gradient|"); axes[1].set_title("Most influential traffic features (attack classes)")
fig.tight_layout(); savefig(fig, "fig09_gradcam_temporal_cnn.png")

# %% [markdown]
# ## 10. Final models for the front end
# After evaluation we train one deployable Temporal CNN and one LightGBM on **all devices except one calibration device** (device 9). The calibration device is used for early stopping and for the 1%-FPR threshold. We save the models, the scaler and a `metadata.json` that the Streamlit app reads.

# %%
CAL_DEV = DEVICES[-1]
tr_idx, cal_idx = np.where(dev != CAL_DEV)[0], np.where(dev == CAL_DEV)[0]
sc_final = fit_scaler(tr_idx)
Xtr_f, Xcal_f = transform(sc_final, tr_idx), transform(sc_final, cal_idx)
set_seed(CFG["seed"]); keras.backend.clear_session()
cnn_final = build_temporal_cnn(len(CLASSES))
cnn_final.fit(make_ds(Xtr_f, y[tr_idx], CFG["cnn_batch"], True), validation_data=make_ds(Xcal_f, y[cal_idx], 1024, False),
              epochs=CFG["cnn_epochs"], class_weight=class_weights(y[tr_idx]),
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)], verbose=0)
tree_final = fit_tree(tabular(Xtr_f), y[tr_idx], tabular(Xcal_f), y[cal_idx])

thr = {
    "Temporal CNN": threshold_at_fpr(1 - cnn_final.predict(Xcal_f, 2048, verbose=0)[y[cal_idx] == 0][:, 0], CFG["target_fpr"]),
    "LightGBM": threshold_at_fpr(1 - tree_proba(tree_final, tabular(Xcal_f))[y[cal_idx] == 0][:, 0], CFG["target_fpr"]),
}
cnn_final.save(MOD / "temporal_cnn.keras")
joblib.dump(tree_final, MOD / "lightgbm.joblib")
joblib.dump(sc_final, MOD / "scaler.joblib")
meta = {"classes": CLASSES, "features": FEATURES, "window": T, "stride": CFG["stride"],
        "transform": "signed_log1p_then_standard_scaler", "target_fpr": CFG["target_fpr"],
        "thresholds": thr, "calibration_device": int(CAL_DEV), "train_devices": [int(d) for d in DEVICES if d != CAL_DEV],
        "lodo_summary": {m: {k: float(res[res.model == m][k].mean()) for k in metrics} for m in models_run},
        "imagenet_weights_loaded": TL_WEIGHTS_OK, "smoke_test": SMOKE}
(MOD / "metadata.json").write_text(json.dumps(meta, indent=2))
print("Saved models to", MOD, "| thresholds:", {k: round(v, 4) for k, v in thr.items()})

# A small demo file for the front end: raw (untransformed) records from the calibration device,
# a benign segment followed by one segment of each attack family, with the true label in a column.
demo_parts = []
for c in CLASSES:
    f_ = files[(files.device == CAL_DEV) & (files.label == c)]
    if len(f_):
        part = pd.read_csv(f_.iloc[0].path, nrows=120 if c == "benign" else 60)
        part["true_label"] = c
        demo_parts.append(part)
if demo_parts:
    pd.concat(demo_parts, ignore_index=True).to_csv(MOD / "demo_traffic.csv", index=False)
    print("Saved demo traffic for the app:", MOD / "demo_traffic.csv")

# %% [markdown]
# ### 10.1 LightGBM feature importance
# The top 20 window features by split gain in the final tree model. Prefixes show whether the last record, the window mean or the window standard deviation was used.

# %%
if HAVE_LGB:
    imp = tree_final.booster_.feature_importance("gain")
    top = np.argsort(imp)[-20:]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(range(len(top)), imp[top] / imp.sum(), color=MODEL_COLORS["LightGBM"], zorder=3)
    ax.set_yticks(range(len(top)), [TAB_FEATURES[i] for i in top], fontsize=7)
    ax.set_xlabel("share of total split gain"); ax.set_title("LightGBM: top 20 features")
    savefig(fig, "fig10_lightgbm_feature_importance.png")
    pd.DataFrame({"feature": TAB_FEATURES, "gain": imp}).sort_values("gain", ascending=False).to_csv(TAB / "lightgbm_feature_importance.csv", index=False)

# %% [markdown]
# ## 11. Summary of findings
# The cell below prints an automatic answer to each research question from this run's numbers. These printed results are what go into the Phase 3 report.

# %%
mean = res.groupby("model")[metrics].mean()
def g(m, k):
    return mean.loc[m, k] if m in mean.index else float("nan")
print(f"RQ1  Recall@1%FPR on unseen devices: CNN {g('Temporal CNN','recall_at_1pct_fpr'):.3f} vs "
      f"LightGBM {g('LightGBM','recall_at_1pct_fpr'):.3f}")
for m in models_run:
    r = res[res.model == m]["recall_at_1pct_fpr"]
    print(f"RQ2  {m}: best device {res.loc[r.idxmax(),'device_name']} ({r.max():.3f}), "
          f"worst device {res.loc[r.idxmin(),'device_name']} ({r.min():.3f}), spread {r.std():.3f}")
for m in models_run:
    print(f"RQ3  {m}: achieved FPR {100*g(m,'achieved_fpr'):.2f}% (target {100*CFG['target_fpr']:.0f}%), "
          f"calibration gap in recall {g(m,'oracle_recall_at_1pct_fpr')-g(m,'recall_at_1pct_fpr'):+.3f}")
if "MobileNetV2 (TL)" in mean.index:
    print(f"RQ4  MobileNetV2 TL {g('MobileNetV2 (TL)','recall_at_1pct_fpr'):.3f} vs temporal CNN "
          f"{g('Temporal CNN','recall_at_1pct_fpr'):.3f} (ImageNet weights loaded: {TL_WEIGHTS_OK})")
print("\nFigures:", sorted(p.name for p in FIG.glob("*.png")))
