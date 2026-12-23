"""Outdoor Jammertest 2025 snapshots with the frozen detectors. The set has no 'clean' class, so only an alarm
rate against transmitted power can be given, not a false-alarm rate. Writes results/jammertest.json."""

import sys, pathlib, json, collections, numpy as np, torch

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from rfi.detect import Detectors, TYPES

torch.set_num_threads(3)
det = Detectors.load(ROOT / "models")  # protocol A calibration; no clean data from this receiver exists
NAMES = [
    "CW",
    "Sweep",
    "PRN",
    "Meaconing",
    "Spoofing",
    "Chirp",
    "ChirpB",
    "Triang",
    "Meac+PRN",
    "Meac+Spoof",
    "Mod",
    "ChirpM",
    "ChirpMS",
    "FmS",
    "Chirp+Spoof",
    "Chirp+PRN",
    "Chirp+PRN+Triang",
]
X, Y = [], []
for f in sorted((ROOT / "data/jammertest").glob("*.npz")):
    z = np.load(f)
    X.append(z["x"][:, :10000].astype(np.float32))
    Y.append(z["y"])
X = np.concatenate(X)
Y = np.concatenate(Y)
X = X[..., 0] + 1j * X[..., 1]
raw = det.raw(X)
al = det.alarms(raw=raw)
ty = raw[1].argmax(1)
out = []
for lab in sorted({tuple(v[:3]) for v in Y.tolist()}):
    k = (Y[:, :3] == np.array(lab, np.float32)).all(1)
    out.append(
        dict(
            type=NAMES[int(lab[0])],
            power_dbm=lab[1],
            bw_mhz=round(lab[2], 2),
            n=int(k.sum()),
            alarm={n: float(v[k].mean()) for n, v in al.items()},
            cnn_type=dict(collections.Counter(TYPES[i] for i in ty[k])),
        )
    )
json.dump(out, open(ROOT / "results/jammertest.json", "w"), indent=1)
for r in out:
    print(
        f"{r['type']:12s} {r['power_dbm']:5.0f} dBm bw {r['bw_mhz']:5} n={r['n']:3d}",
        {n[:9]: round(v, 2) for n, v in r["alarm"].items()},
        r["cnn_type"],
    )
