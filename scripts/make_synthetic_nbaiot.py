"""Create a tiny synthetic dataset with the same file layout and 115 columns as N-BaIoT (Kaggle layout).

It is used ONLY for the automated smoke test (scripts/smoke_test.sh) so the whole pipeline can be
checked in a few minutes without downloading the real 2 GB dataset. The numbers are random; results
on this data are meaningless.

Usage:  python scripts/make_synthetic_nbaiot.py <out_dir> [rows_per_file]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAMBDAS = ["L5", "L3", "L1", "L0.1", "L0.01"]
STREAMS = {"MI_dir": ["weight", "mean", "variance"], "H": ["weight", "mean", "variance"],
           "HH": ["weight", "mean", "std", "magnitude", "radius", "covariance", "pcc"],
           "HH_jit": ["weight", "mean", "variance"],
           "HpHp": ["weight", "mean", "std", "magnitude", "radius", "covariance", "pcc"]}
FEATURES = [f"{s}_{l}_{st}" for s, stats in STREAMS.items() for l in LAMBDAS for st in stats]
assert len(FEATURES) == 115

GAFGYT = ["combo", "junk", "scan", "tcp", "udp"]
MIRAI = ["ack", "scan", "syn", "udp", "udpplain"]
NO_MIRAI = {3, 7}   # Ennio doorbell and Samsung webcam have no Mirai traffic in N-BaIoT


def make(out_dir, rows):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    labels = ["benign"] + [f"gafgyt.{a}" for a in GAFGYT] + [f"mirai.{a}" for a in MIRAI]
    class_shift = {lab: rng.normal(0, 1.5, 115) for lab in labels}
    for dev in range(1, 10):
        dev_shift = rng.normal(0, 0.7, 115)       # device-specific traffic signature
        for lab in labels:
            if lab.startswith("mirai") and dev in NO_MIRAI:
                continue
            base = np.cumsum(rng.normal(0, 0.3, (rows, 115)), axis=0) * 0.1   # temporal correlation
            x = np.exp(np.clip(base + class_shift[lab] + dev_shift, -5, 12))
            pd.DataFrame(x, columns=FEATURES).to_csv(out / f"{dev}.{lab}.csv", index=False)
    print("wrote synthetic N-BaIoT to", out)


if __name__ == "__main__":
    make(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic", int(sys.argv[2]) if len(sys.argv) > 2 else 400)
