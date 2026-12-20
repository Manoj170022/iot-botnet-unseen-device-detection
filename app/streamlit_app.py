"""IoT Botnet Detector — Streamlit front end.

Upload N-BaIoT-format traffic records (CSV with the 115 feature columns) and the app:
  1. cuts them into the same windows used in training (10 consecutive records),
  2. applies the saved preprocessing (signed log transform + training scaler),
  3. scores every window with the Temporal CNN and/or LightGBM,
  4. raises an alarm when the attack score exceeds the threshold calibrated at 1% FPR
     on a device that was NOT used for training.

Run from the repository root:   streamlit run app/streamlit_app.py
The models in models/ are produced by the notebook (section 10).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
COLORS = {"Temporal CNN": "#257de0", "LightGBM": "#f47230"}

st.set_page_config(page_title="IoT Botnet Detector", page_icon="🛡️", layout="wide")


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading models…")
def load_models():
    meta = json.loads((MODEL_DIR / "metadata.json").read_text())
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    models = {}
    if (MODEL_DIR / "lightgbm.joblib").exists():
        models["LightGBM"] = joblib.load(MODEL_DIR / "lightgbm.joblib")
    if (MODEL_DIR / "temporal_cnn.keras").exists():
        from tensorflow import keras  # imported lazily: TensorFlow is slow to load
        models["Temporal CNN"] = keras.models.load_model(MODEL_DIR / "temporal_cnn.keras")
    return meta, scaler, models


# ---------------------------------------------------------------- pipeline (mirrors the notebook)
def to_windows(df, meta, stride):
    missing = [c for c in meta["features"] if c not in df.columns]
    if missing:
        raise ValueError(f"{len(missing)} required columns are missing, e.g. {missing[:3]}")
    X = np.nan_to_num(df[meta["features"]].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    T = meta["window"]
    if len(X) < T:
        raise ValueError(f"Need at least {T} records, got {len(X)}.")
    starts = np.arange(0, len(X) - T + 1, stride)
    W = sliding_window_view(X, T, axis=0)[starts].transpose(0, 2, 1)
    return np.sign(W) * np.log1p(np.abs(W)), starts


def scale(W, scaler):
    return ((W - scaler.mean_.astype(np.float32)) / scaler.scale_.astype(np.float32)).astype(np.float32)


def tabular(W):
    return np.concatenate([W[:, -1, :], W.mean(1), W.std(1)], axis=1)


def predict(name, model, Ws, n_classes):
    if name == "Temporal CNN":
        return model.predict(Ws, batch_size=2048, verbose=0)
    p = model.predict_proba(tabular(Ws))
    full = np.zeros((len(Ws), n_classes), np.float32)
    full[:, model.classes_.astype(int)] = p
    return full


# ---------------------------------------------------------------- UI
st.title("🛡️ IoT Botnet Detector")
st.caption("Detects BASHLITE botnet traffic on IoT devices, including device types the model never saw "
           "in training. Pattern Recognition project, University of Europe for Applied Sciences, "
           "by Manoj Kumar Reddy Katta and Ankith Mandalmane Chandregowda.")

if not (MODEL_DIR / "metadata.json").exists():
    st.error("No trained models found in `models/`. Run the notebook (it saves `temporal_cnn.keras`, "
             "`lightgbm.joblib`, `scaler.joblib` and `metadata.json`) and copy those files into `models/`.")
    st.stop()

meta, scaler, models = load_models()
classes = meta["classes"]

with st.sidebar:
    st.header("Settings")
    chosen = st.multiselect("Models", list(models), default=list(models))
    stride = st.slider("Window stride (records)", 1, meta["window"], meta.get("stride", 5),
                       help="Step between consecutive windows. 1 = score every record position.")
    st.markdown(f"**Alarm threshold**: calibrated so that {meta['target_fpr']:.0%} of benign windows "
                f"on calibration device {meta['calibration_device']} raise an alarm.")
    override = st.checkbox("Override threshold")
    custom_thr = st.slider("Custom threshold (attack score)", 0.0, 1.0, 0.5, 0.01, disabled=not override)
    st.divider()
    st.subheader("Evaluation summary")
    st.caption("Mean over 9 leave-one-device-out folds")
    summ = meta.get("lodo_summary", {})
    if summ:
        st.dataframe(pd.DataFrame(summ).T[["recall_at_1pct_fpr", "achieved_fpr", "roc_auc", "macro_f1"]]
                     .rename(columns={"recall_at_1pct_fpr": "recall@1%FPR", "achieved_fpr": "FPR",
                                      "roc_auc": "AUC", "macro_f1": "macro-F1"}).round(3))

src = st.radio("Traffic source", ["Upload a CSV", "Use the demo file"], horizontal=True)
df = None
if src == "Upload a CSV":
    up = st.file_uploader("N-BaIoT-format CSV (115 feature columns, one row per record, in time order)", type="csv")
    if up is not None:
        df = pd.read_csv(up)
else:
    demo = MODEL_DIR / "demo_traffic.csv"
    if demo.exists():
        df = pd.read_csv(demo)
        st.info("Demo: benign traffic followed by each BASHLITE attack, from the calibration device.")
    else:
        st.warning("`models/demo_traffic.csv` not found. The notebook creates it.")

if df is not None and chosen:
    try:
        W, starts = to_windows(df, meta, stride)
    except ValueError as e:
        st.error(str(e)); st.stop()
    Ws = scale(W, scaler)
    has_truth = "true_label" in df.columns
    T = meta["window"]

    c1, c2 = st.columns(2)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Windows analysed", f"{len(Ws):,}")

    timeline = pd.DataFrame({"window_start_record": starts})
    for name in chosen:
        P = predict(name, models[name], Ws, len(classes))
        score = 1 - P[:, 0]
        thr = custom_thr if override else meta["thresholds"][name]
        alarm = score > thr
        pred = np.array(classes)[P.argmax(1)]
        timeline[f"{name} score"] = score

        st.subheader(name)
        a, b, c = st.columns(3)
        a.metric("Alarms", f"{alarm.sum():,}", f"{alarm.mean():.1%} of windows", delta_color="off")
        b.metric("Threshold", f"{thr:.4f}" if thr >= 1e-3 else f"{thr:.1e}")
        verdict = "🚨 Botnet activity detected" if alarm.mean() > 0.05 else "✅ Looks benign"
        c.metric("Verdict", verdict)
        if has_truth:
            truth = df["true_label"].to_numpy()[starts + T - 1]
            is_attack = truth != "benign"
            st.write(f"Against the true labels: attack recall **{alarm[is_attack].mean():.1%}**, "
                     f"false-alarm rate **{alarm[~is_attack].mean():.1%}**, "
                     f"class accuracy **{(pred == truth).mean():.1%}**.")
        counts = pd.Series(pred).value_counts().reindex(classes).fillna(0).astype(int)
        st.bar_chart(counts, color=COLORS.get(name), horizontal=True, height=220)

    st.subheader("Attack score over time")
    st.line_chart(timeline.set_index("window_start_record"),
                  color=[COLORS[n] for n in chosen], height=300)
    st.caption("Each point is one window. An alarm fires when the score exceeds that model's threshold.")
    st.download_button("Download per-window results (CSV)", timeline.to_csv(index=False),
                       "predictions.csv", "text/csv")
elif df is not None:
    st.warning("Select at least one model in the sidebar.")
