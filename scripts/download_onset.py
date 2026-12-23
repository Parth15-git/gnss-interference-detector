"""Fine snapshots around the real spoofer start in SS-33 (level jump between 51.7 s and 55 s)."""

import pathlib, json, numpy as np
from scipy.signal import resample_poly
from httprange import HttpFile, zenodo

OUT = pathlib.Path(__file__).parents[1] / "data/tuni"
m = json.loads((OUT / "SS33_delayed.json").read_text())
f = HttpFile(zenodo(m["record"], m["file"]), block=1)
ts = np.arange(51.8, 55.01, 0.1)
X, R = [], []
for t in ts:
    a = int(round(t * 50e6)) * 4
    x = np.frombuffer(f._get(a, a + 2000000 - 1).content, ">i2").astype(np.float32).reshape(-1, 2)
    z = resample_poly(x, 1, 5, axis=0)
    r = float(np.sqrt((z**2).mean()))
    R.append(r)
    X.append(np.clip(np.round(z / r * 2000), -32767, 32767).astype(np.int16))
np.savez(OUT / "SS33_onset.npz", x=np.stack(X), t=ts, rms=np.array(R))
print([(round(a, 1), round(b, 1)) for a, b in zip(ts, R)])
