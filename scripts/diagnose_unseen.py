"""Exploratory (after the result): what is in the recordings that alarm all the time? Writes results/unseen_diagnosis.json."""

import sys, pathlib, json, numpy as np

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from rfi.selfwhite import *

J = json.load(open(ROOT / "results/unseen.json"))
out = {}
for n in ["CTTC", "USRP B205", "IFEN SX3", "USRP 2950", "HackRF", "BladeRF", "tag_AF19"]:
    m = json.loads((ROOT / f"data/heldout/{n}.json").read_text())
    x, fs, off = to_complex(np.load(ROOT / f"data/heldout/{n}.npz")["x"], m)
    p = (np.abs(x - x.mean(-1, keepdims=True)) ** 2).mean(-1)
    x = x[p > 0]
    p = p[p > 0]
    X = whiten(x)
    P = np.abs(X) ** 2
    k = P.argmax(-1)
    f = np.fft.fftfreq(N, 1 / fs)[k]
    share = P.max(-1) / N
    big = share > 0.01
    y = np.fft.ifft(X, axis=-1)
    r = np.abs(np.fft.ifft(P, axis=-1))
    L = max_lag_for(fs)
    lag = 40 + r[:, 40:L].argmax(-1)
    v, c = np.unique(np.round(f / fs * N / 4).astype(int) * 4, return_counts=True)
    o = np.argsort(-c)[:3]
    Q = np.fft.fftshift(P.mean(0))
    top = np.argsort(-Q)[:200]
    pk = []
    for i in top:
        if all(abs(i - j) > 6 for j in pk):
            pk.append(int(i))
        if len(pk) == 6:
            break
    out[n] = d = dict(
        false_alarm=J["receivers"][n]["fa"]["Self-whitened test"],
        windows_with_line_above_1pct=float(big.mean()),
        median_line_share=float(np.median(share)),
        commonest_line_khz=[[round(v[i] * fs / N / 1e3, 1), int(c[i])] for i in o],
        steady_lines_khz_and_db=[
            [round((i - N / 2) * fs / N / 1e3, 1), round(10 * np.log10(Q[i] / np.median(Q)), 1)] for i in pk
        ],
        median_repeat_us=float(np.median(lag) / fs * 1e6),
        median_repeat_strength=float(np.median(r[:, 40:L].max(-1))),
        level_spread_db=float(10 * np.log10(np.percentile(p, 95) / np.percentile(p, 5))),
    )
    print(n, "n", len(x), json.dumps(d, default=float))
S = {}
JN = J["jn"]
for k in next(iter(J["receivers"].values()))["fa"]:
    R = {n: r for n, r in J["receivers"].items()}
    ten = [r for n, r in R.items() if not n.startswith("tag")]
    ok = [r for r in ten if "pd" in r and r["fa"][k] <= 0.03]
    S[k] = dict(
        types_ok=sum(r["fa"][k] <= 0.03 for r in ten),
        types=len(ten),
        tags_ok=sum(r["fa"][k] <= 0.03 for n, r in R.items() if n.startswith("tag")),
        n_pd=len(ok),
        pd0={
            a: float(np.mean([r["pd"][k][a][JN.index(0)] for r in ok])) if ok else None
            for a in ("tone", "chirp", "pulsed")
        },
        pdm10={
            a: float(np.mean([r["pd"][k][a][JN.index(-10)] for r in ok])) if ok else None
            for a in ("tone", "chirp", "pulsed")
        },
    )
    print(k, S[k])
json.dump(
    dict(recordings=out, by_group=S),
    open(ROOT / "results/unseen_diagnosis.json", "w"),
    indent=1,
    default=float,
)
