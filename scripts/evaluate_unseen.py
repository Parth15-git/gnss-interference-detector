"""One-shot test on held-out receivers, following docs/test_plan_unseen_receivers.md. Writes results/unseen.json."""

import sys, pathlib, json, numpy as np, torch

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from scipy.stats import norm
from rfi import gnss as g, core as c
from rfi.detect import Detectors
from rfi.selfwhite import *

torch.set_num_threads(3)
D = ROOT / "data"
cplx = lambda a: a[..., 0].astype(np.float32) + 1j * a[..., 1].astype(np.float32)
FAR = 0.01


def white(n=10000, s=9):
    r = np.random.default_rng(s)
    return (
        (r.standard_normal((100, N)) + 1j * r.standard_normal((100, N))).astype(np.complex64)
        for _ in range(n // 100)
    )


EDGE = norm.ppf(np.arange(1, 16) / 16)


def t_kurt(x):
    p = np.abs(x - x.mean(-1, keepdims=True)) ** 2
    return np.abs((p**2).mean(-1) / p.mean(-1) ** 2 - 2)


def t_gof(x):
    x = x - x.mean(-1, keepdims=True)
    v = np.stack([x.real, x.imag], -2)
    v = v / v.std(-1, keepdims=True)
    k = np.searchsorted(EDGE, v)
    h = np.stack([(k == i).sum(-1) for i in range(16)], -1)
    return ((h - N / 16) ** 2 / (N / 16)).sum(-1).max(-1)


def t_psd(x):
    x = c.normalise(x)
    S = (np.abs(np.fft.fft(x.reshape(*x.shape[:-1], N // 256, 256) * np.hanning(256), axis=-1)) ** 2).mean(-2)
    return S.max(-1) / np.median(S, -1)


def t_sk(x):
    return statistics(x, 4096, False)[..., 3]


simple = {"Kurtosis": t_kurt, "Goodness of fit": t_gof, "Spectral kurtosis": t_sk, "Spectrum peak": t_psd}
thr = {k: float(np.quantile(np.concatenate([f(w) for w in white()]), 1 - FAR)) for k, f in simple.items()}


def links(p, m=240):
    x = np.load(p, mmap_mode="r")
    return np.stack([cplx(np.asarray(x[i : i + N])) for i in np.linspace(500_000, len(x) - N, m).astype(int)])


dev = [links(p) for p in sorted((D / "links").glob("*CLEAN*.npy"))]
for n in ("C5", "C1", "C3", "SS33_delayed"):
    z = np.load(D / f"tuni/{n}.npz")
    x = cplx(z["x"])
    x = x[z["t"] < 50] if n[0] == "S" else x
    dev.append(x[:, : 12 * N].reshape(-1, N)[:240])
ml = Detectors.load(ROOT / "models")
ml.wh = None
ml.calibrate(np.concatenate(dev))
MLN = ["CNN", "Random forest", "All statistics (anomaly)"]
cache = {}


def own(fs, on):
    k = (max_lag_for(fs), on)
    cache[k] = cache.get(k) or SelfWhitened(k[0], on=on)
    return cache[k]


def run(x, fs):
    o = {
        "Self-whitened test": own(fs, True)(x)[0],
        "Same, no whitening": own(fs, False)(x)[0],
        **{k: f(x) > thr[k] for k, f in simple.items()},
    }
    a = ml.alarms(x)
    return {**o, **{k: a[k] for k in MLN}}


rng = np.random.default_rng(77)
JN = [-20, -15, -10, -5, 0, 5, 10]
res = {}
for f in sorted((D / "heldout").glob("*.npz")):
    m = json.loads(f.with_suffix(".json").read_text())
    x, fs, _ = to_complex(np.load(f)["x"], m)
    alive = (np.abs(x - x.mean(-1, keepdims=True)) ** 2).mean(-1) > 0
    skipped = int((~alive).sum())
    x = x[alive]
    r = dict(
        n=len(x),
        skipped=skipped,
        fs=fs,
        bits=m["bits"],
        fa={k: float(v.mean()) for k, v in run(x, fs).items()},
    )
    r["parts"] = dict(zip(STATS, own(fs, True)(x)[1].mean(0).tolist()))
    if m["bits"] >= 4:
        r["pd"] = {}
        pw = np.sqrt((np.abs(x - x.mean()) ** 2).mean())
        for kind in g.JAM[1:]:
            for q in JN:
                w = x[rng.integers(len(x), size=30)]
                y = w + 10 ** (q / 20) * pw * np.stack([g.jammer(rng, kind, N) for _ in range(30)])
                y = np.round(y.real) + 1j * np.round(y.imag)
                for k, v in run(y.astype(np.complex64), fs).items():
                    r["pd"].setdefault(k, {}).setdefault(kind, []).append(float(v.mean()))
    res[f.stem] = r
    print(
        f"{f.stem:11s}",
        {k[:14]: round(100 * v, 1) for k, v in r["fa"].items()},
        "| parts",
        {k[:4]: round(100 * v, 1) for k, v in r["parts"].items()},
        flush=True,
    )
K = list(next(iter(res.values()))["fa"])
S = {}
for k in K:
    fa = np.array([r["fa"][k] for r in res.values()])
    P = {
        kind: np.mean([r["pd"][k][kind] for r in res.values() if "pd" in r], 0).tolist() for kind in g.JAM[1:]
    }
    S[k] = dict(
        receivers_ok=int((fa <= 0.03).sum()),
        receivers=len(fa),
        median_fa=float(np.median(fa)),
        worst_fa=float(fa.max()),
        pd=P,
        pd0=float(np.mean([P[a][JN.index(0)] for a in ("tone", "chirp", "pulsed")])),
    )
    print(
        f"{k:26s} within 3 %: {S[k]['receivers_ok']}/{len(fa)}  median {100 * S[k]['median_fa']:.1f} %  worst {100 * S[k]['worst_fa']:.0f} %  Pd at 0 dB {S[k]['pd0']:.2f}",
        {a: np.round(b, 2).tolist() for a, b in P.items()},
    )
json.dump(dict(jn=JN, receivers=res, summary=S), open(ROOT / "results/unseen.json", "w"), indent=1)
