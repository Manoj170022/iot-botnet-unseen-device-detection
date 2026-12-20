# Trained models

These files are created by section 10 of the notebook. Copy them here from the Kaggle *Output* tab (`/kaggle/working/models/`):

| File | Contents |
|---|---|
| `temporal_cnn.keras` | final Temporal CNN (trained on devices 1–8) |
| `lightgbm.joblib` | final LightGBM classifier |
| `scaler.joblib` | StandardScaler fitted on the training devices (applied after the signed-log transform) |
| `metadata.json` | class names, feature order, window size, 1%-FPR thresholds, LODO summary |
| `demo_traffic.csv` | short labelled traffic sample used by the app's demo mode |
