"""Spoofing: simulated held-out set and real TUNI recordings, following docs/evaluation_rules.md. Writes results/spoofing.json."""

import sys, pathlib, json, pickle, numpy as np

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score
from rfi import core as c, gnss as g

D = ROOT / "data"
_cor = None


def run(x):
    global _cor
    _cor = _cor or g.Correlator()
    return _cor(x)


def cplx(a):
    return a[..., 0].astype(np.float32) + 1j * a[..., 1].astype(np.float32)


if __name__ == "__main__":
    cache = D / "corr_real.npz"
    done = dict(np.load(cache)) if cache.exists() else {}
    with Pool(3) as p:
        for f in sorted((D / "tuni").glob("*.npz")):
            if f.stem in done or f.stem.startswith("C7"):
                continue  # copies of C5
            z = np.load(f)
            done[f.stem] = np.stack(p.map(run, list(cplx(z["x"]))))
            done[f.stem + "__t"] = z["t"]
            np.savez(cache, **done)
            print(f.stem, flush=True)
        if "LINKS10_clean" not in done:
            x = np.load(next((D / "links").glob("*10Mhz*CLEAN_0.npy")), mmap_mode="r")
            s = np.linspace(0, len(x) - 100000, 24).astype(int)
            done["LINKS10_clean"] = np.stack(p.map(run, [cplx(np.asarray(x[i : i + 100000])) for i in s]))
            np.savez(cache, **done)
    lr = pickle.load(open(ROOT / "models/spoof_lr.pkl", "rb"))
    z = np.load(D / "sim/spoof.npz")
    y = z["y"]
    k = g.SPOOF_FEATURES.index
    DET = {
        "Second correlation peak": lambda F: F[:, k("max_second_peak")],
        "Strongest satellite C/N0": lambda F: F[:, k("max_cn0")],
        "Number of satellites": lambda F: F[:, k("n_acquired")],
        "Logistic regression": lr.decision_function,
    }
    on = done["SS33_delayed__t"]
    R33 = done["SS33_delayed"]
    test_clean = {n: done[n] for n in ("C1", "C3")}
    test_clean["SS33 before 50 s"] = R33[on < 50]
    sp = {
        n: done[n]
        for n in sorted(done)
        if n[:4] in ("SS17", "SS18", "SS20", "SS27", "SS28", "SS29") and not n.endswith("__t")
    }
    sp["SS33 55-148 s"] = R33[(on > 55.5) & (on < 149)]
    out = {}
    Fsim = g.spoof_features(z["R"])
    cal = np.concatenate([g.spoof_features(done["LINKS10_clean"]), g.spoof_features(done["C5"])])
    for n, d in DET.items():
        th0 = c.threshold(d(Fsim[:600])[y[:600] == 0])
        th = c.threshold(d(cal))
        s = d(Fsim[600:])
        yy = y[600:]
        r = lambda G, t: {a: float((d(g.spoof_features(b)) > t).mean()) for a, b in G.items()}
        neg = np.concatenate([d(g.spoof_features(b)) for b in test_clean.values()])
        pos = np.concatenate([d(g.spoof_features(b)) for b in sp.values()])
        out[n] = dict(
            sim=dict(
                pd=float((s[yy == 1] > th0).mean()),
                false_alarm=float((s[yy == 0] > th0).mean()),
                auc=float(roc_auc_score(yy, s)),
            ),
            real=dict(
                threshold=th,
                false_alarm=r(test_clean, th),
                pd=r(sp, th),
                auc=float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos])),
            ),
            real_sim_threshold=dict(false_alarm=r(test_clean, th0), pd=r(sp, th0)),
            ss33=dict(t=on.tolist(), score=d(g.spoof_features(R33)).tolist()),
        )
        z33 = np.load(D / "tuni/SS33_onset.npz")
        start = float(z33["t"][np.flatnonzero(z33["rms"] > 1.15 * z33["rms"][0])[0]])
        a = d(g.spoof_features(done["SS33_onset"])) > th
        hit = np.flatnonzero(a & (z33["t"] >= start))
        out[n]["onset"] = dict(
            level_jump_s=start,
            first_alarm_s=float(z33["t"][hit[0]]) if len(hit) else None,
            alarms_before=int(a[z33["t"] < start].sum()),
            on_windows=int((z33["rms"] > 10).sum()),
            on_detected=int((a & (z33["rms"] > 10)).sum()),
            off_windows=int((z33["rms"] < 8).sum()),
            off_alarms=int((a & (z33["rms"] < 8)).sum()),
            t=z33["t"].tolist(),
            score=d(g.spoof_features(done["SS33_onset"])).tolist(),
            rms=z33["rms"].tolist(),
        )
    out["n_windows"] = {
        a: len(b)
        for a, b in {**test_clean, **sp, "LINKS10_clean": done["LINKS10_clean"], "C5": done["C5"]}.items()
    }
    json.dump(out, open(ROOT / "results/spoofing.json", "w"), indent=1)
    med = {
        n: dict(zip(g.SPOOF_FEATURES, np.median(g.spoof_features(b), 0).round(2).tolist()))
        for n, b in {"LINKS10": done["LINKS10_clean"], "C5": done["C5"], **test_clean, **sp}.items()
    }
    for n, m in med.items():
        print(f"{n:18s}", m)
    for n, b in {"C5": done["C5"], **test_clean, **sp}.items():
        h = np.median(b, 0)
        print(
            n,
            "PRNs seen",
            [
                (int(i + 1), round(float(h[i, 0]), 1), round(float(h[i, 1]), 1))
                for i in np.flatnonzero(h[:, 0] > 4.2)
            ],
        )
    for n in DET:
        print(
            n,
            {k: v for k, v in out[n]["onset"].items() if k not in ("t", "score", "rms")},
            json.dumps({k: v for k, v in out[n].items() if k not in ("ss33", "onset")}),
        )
