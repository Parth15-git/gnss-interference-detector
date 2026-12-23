"""Jamming: simulated test set and real recordings, following docs/evaluation_rules.md. Writes results/jamming.json.
Protocol A (fixed in advance): one threshold from LINKS 10 MHz clean + TUNI C-5, no whitening.
Protocol B (added after seeing A): each receiver whitened and calibrated on its own clean recording. Same models."""

import sys, pathlib, json, numpy as np, torch

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score
from rfi import core as c, gnss as g
from rfi.detect import Detectors

torch.set_num_threads(3)
D = ROOT / "data"
W = 10000
START = 50  # ms dropped: jammed files open with a ~20 ms level transient
cplx = lambda a: a[..., 0].astype(np.float32) + 1j * a[..., 1].astype(np.float32)
new = lambda: Detectors.load(ROOT / "models")


def links(p, most=300):
    x = np.load(p, mmap_mode="r")
    fs = json.loads(p.with_suffix(".json").read_text())["fs"]
    k = int(fs / 1e3)
    n = len(x) // k
    idx = np.unique(np.linspace(START, n - 1, min(n - START, most)).astype(int))
    X = np.stack([cplx(np.asarray(x[i * k : (i + 1) * k])) for i in idx])
    return (resample_poly(X, 1, 2, axis=1).astype(np.complex64) if fs > 11e6 else X), int(fs / 1e6)


recs = []  # name, role, kind, windows, receiver, fs
for p in sorted((D / "links").glob("*.npy")):
    X, fs = links(p)
    clean = "CLEAN" in p.name
    q = p.stem.split("_")
    kind = "clean" if clean else q[-2] if fs == 10 else q[-1]
    recs.append(
        (
            f"LINKS{fs} " + ("clean" if clean else kind + "_" + (q[-1] if fs == 10 else "85")),
            ("calib" if fs == 10 else "clean-test") if clean else "jam",
            kind,
            X,
            "LINKS",
            fs,
        )
    )
for n in (
    "C5",
    "C1",
    "C3",
    "SS33_delayed",
):  # SS33 is spoofed from about 53 s on; C7 and C7_multipath are copies of C5 (check_duplicates.py)
    z = np.load(D / f"tuni/{n}.npz")
    X = cplx(z["x"])
    X = X[z["t"] < 50] if n.startswith("SS33") else X
    recs.append((n, "calib" if n == "C5" else "clean-test", "clean", X.reshape(-1, W), "TUNI", 50))
names = [r[0] for r in recs]
cal = {r[4]: r for r in recs if r[1] == "calib"}

# --- simulated ---
Z, V = np.load(D / "sim/jam_test.npz"), np.load(D / "sim/jam_val.npz")
ys, js = Z["y"], Z["jnr"]
grid = np.unique(js[ys > 0])
d = new()
d.wh = None
raws = (Z["F"], c.cnn_logits(d.net, Z["S"].astype(np.float32)))
v0 = V["y"] == 0
dsim = d.calibrate(raw=(V["F"][v0], c.cnn_logits(d.net, V["S"][v0].astype(np.float32))))
sc = dsim.scores(raw=raws)
sim = {}
for n, s in sc.items():
    a = s > dsim.thr[n]
    sim[n] = dict(
        false_alarm=float(a[ys == 0].mean()),
        auc=float(roc_auc_score(ys > 0, s)),
        pd={k: [float(a[(ys == i + 1) & (js == q)].mean()) for q in grid] for i, k in enumerate(g.JAM[1:])},
    )
ok = (ys == 0) | (js >= 0)
cm = np.zeros((5, 5))
np.add.at(cm, (ys[ok], raws[1][ok].argmax(1)), 1)
out = dict(
    jnr_grid=grid.tolist(),
    simulated=sim,
    sim_confusion_jnr_ge0=(cm / cm.sum(1, keepdims=True)).round(3).tolist(),
    recordings=[(r[0], r[1], len(r[3])) for r in recs],
)

# --- real ---
nmin = min(len(r[3]) for r in cal.values())
even = lambda X: X[np.linspace(0, len(X) - 1, nmin).astype(int)]
dA = new()
dA.wh = None
dA.calibrate(np.concatenate([even(r[3]) for r in cal.values()]))
dB = {}
for k, r in cal.items():
    dB[k] = new()
    dB[k].calibrate(r[3], whiten=True)
    dB[k].save_calibration(ROOT / f"models/calibration_{k}.json")
dA.save_calibration(ROOT / "models/calibration.json")


def summary(dets, thr=None):
    fa, pd, auc, ty = {}, {}, {}, {}
    S = []
    for r in recs:
        dt = dets(r[4])
        raw = dt.raw(r[3])
        th = thr or dt.thr
        s = {k: v for k, v in dt.scores(raw=raw).items() if k in th}
        S.append(s)
        ty[r[0]] = [float((raw[1].argmax(1) == k).mean()) for k in range(5)]
        if r[1] != "calib":
            (pd if r[1] == "jam" else fa)[r[0]] = {n: float((v > th[n]).mean()) for n, v in s.items()}
    res = {}
    for n in S[0]:
        f, p = [v[n] for v in fa.values()], [v[n] for v in pd.values()]
        neg = np.concatenate([s[n] for s, r in zip(S, recs) if r[1] == "clean-test"])
        pos = np.concatenate([s[n] for s, r in zip(S, recs) if r[1] == "jam"])
        res[n] = dict(
            false_alarm_mean=float(np.mean(f)),
            false_alarm_max=max(f),
            pd_mean=float(np.mean(p)),
            pd_min=min(p),
            recordings_detected=int(sum(x > 0.5 for x in p)),
            n_jam_recordings=len(p),
            auc=float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])),
            false_alarm={k: v[n] for k, v in fa.items()},
            pd={k: v[n] for k, v in pd.items()},
        )
    return res, ty


out["real_A"], out["type_A"] = summary(lambda k: dA)
out["real_B"], out["type_B"] = summary(lambda k: dB[k])
s0, _ = summary(lambda k: dsim)
out["real_simulated_threshold"] = {
    n: {k: v[k] for k in ("false_alarm_mean", "pd_mean")} for n, v in s0.items()
}
# --- semi-real: real jammed windows added to real clean windows at a chosen total-power ratio (an UPPER limit on J/N) ---
rng = np.random.default_rng(3)
base = {r[5]: r for r in recs if r[2] == "clean" and r[4] == "LINKS"}
grid2 = list(range(-30, 1, 5))
acc = {p: {n: [[] for _ in grid2] for n in dA.thr} for p in "AB"}
for r in recs:
    if r[1] != "jam":
        continue
    for i, w in enumerate(grid2):
        b, m = rng.integers(len(base[r[5]][3]), size=40), rng.integers(len(r[3]), size=40)
        x = c.normalise(base[r[5]][3][b]) + 10 ** (w / 20) * c.normalise(r[3][m])
        for p, dt in (("A", dA), ("B", dB["LINKS"])):
            for n, a in dt.alarms(x).items():
                acc[p][n][i].append(float(a.mean()))
out["mixed"] = dict(
    ratio_db=grid2, **{p: {n: [float(np.mean(q)) for q in v] for n, v in a.items()} for p, a in acc.items()}
)
json.dump(out, open(ROOT / "results/jamming.json", "w"), indent=1)
print("SIM", grid)
[
    print(
        f"  {n:26s} FA {v['false_alarm']:.3f} AUC {v['auc']:.3f}", np.mean(list(v["pd"].values()), 0).round(2)
    )
    for n, v in sim.items()
]
print(cm.astype(int))
for p in ("real_A", "real_B"):
    print(p)
    [
        print(
            f"  {n:26s} FA mean {v['false_alarm_mean']:.3f} max {v['false_alarm_max']:.3f} | Pd mean {v['pd_mean']:.3f} min {v['pd_min']:.3f} rec {v['recordings_detected']}/{v['n_jam_recordings']} AUC {v['auc']:.3f}",
            {k: round(x, 3) for k, x in v["false_alarm"].items()},
        )
        for n, v in out[p].items()
    ]
print("sim thr", json.dumps(out["real_simulated_threshold"]))
print("mixed", grid2)
for p in "AB":
    [print(" ", p, f"{n:26s}", np.round(v, 2)) for n, v in out["mixed"][p].items()]
print("weakest", {n: sorted(v["pd"].items(), key=lambda q: q[1])[:4] for n, v in out["real_B"].items()})
