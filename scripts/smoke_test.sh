#!/usr/bin/env bash
# End-to-end check of the whole pipeline on a tiny synthetic dataset (CPU, ~5 minutes).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="$(mktemp -d)"
python "$ROOT/scripts/make_synthetic_nbaiot.py" "$WORK/data" 400
cd "$WORK"
SMOKE=1 MPLBACKEND=Agg DATA_DIR="$WORK/data" OUTPUT_DIR="$WORK" python "$ROOT/notebooks/iot_botnet_unseen_devices.py"
test -f "$WORK/models/temporal_cnn.keras"
test -f "$WORK/models/metadata.json"
test "$(ls "$WORK/outputs/figures"/*.png | wc -l)" -ge 11
echo "SMOKE TEST PASSED (outputs in $WORK)"
