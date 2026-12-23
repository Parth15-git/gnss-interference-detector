"""Is each held-out file decoded correctly? Look for GPS satellites (no interference detector involved)."""

import sys, pathlib, json, numpy as np

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from scipy.signal import resample_poly
from fractions import Fraction
from rfi import gnss as g
from rfi.selfwhite import to_complex

c = g.Correlator()
for f in sorted((ROOT / "data/heldout").glob("*.npz")):
    if f.stem.startswith("tag"):
        continue  # 4 ms, 1-bit: satellites already listed by the data authors
    m = json.loads(f.with_suffix(".json").read_text())
    x, fs, off = to_complex(np.load(f)["x"][:10], m)
    k = 1 if f.stem.startswith("tag") else 10
    y = x[: 4 if k == 1 else 10].reshape(-1) * np.exp(
        -2j * np.pi * off * np.arange(x[: 4 if k == 1 else 10].size) / fs
    )
    r = Fraction(5e6 / fs).limit_denominator(1100)
    z = resample_poly(y, r.numerator, r.denominator)
    z = z[: len(z) // 5000 * 5000][:100000]
    if len(z) < 5000:
        print(f.stem, "pieces shorter than 1 ms, not checked")
        continue
    # correlator averages pairs when given 10 MHz input; feed 5 MHz directly as pairs
    R = c(np.repeat(z.astype(np.complex64), 2))
    i = np.argsort(-R[:, 0])[:5]
    print(
        f"{f.stem:12s} fs {m['fs'] / 1e6:7.3f} n {len(np.load(f)['x']):4d} ms {len(z) / 5000:4.0f} best PRNs",
        [(int(a + 1), round(float(R[a, 0]), 1), int(R[a, 2])) for a in i],
    )
