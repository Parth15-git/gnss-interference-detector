"""Simulated training/validation/test sets. Usage: make_sim.py jam | spoof | noise"""

import sys, pathlib, time, numpy as np

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from multiprocessing import Pool
from rfi import gnss as g, core as c

OUT = ROOT / "data/sim"
OUT.mkdir(parents=True, exist_ok=True)
JNRS = np.arange(-25, 21, 5)


def jam(job):
    seed, kinds, jnrs = job
    rng = np.random.default_rng(seed)
    X = np.stack([g.jam_window(rng, g.JAM[k], j) for k, j in zip(kinds, jnrs)])
    return c.features(X), c.spectrogram(X).astype(np.float16)


def run_jam(pool, name, seed, y, jnr, B=50):
    jobs = [((seed, i), y[i : i + B], jnr[i : i + B]) for i in range(0, len(y), B)]
    r = pool.map(jam, jobs)
    np.savez(
        OUT / f"jam_{name}.npz",
        F=np.concatenate([a for a, _ in r]),
        S=np.concatenate([b for _, b in r]),
        y=y,
        jnr=jnr,
    )


_cor = None


def spoof(job):
    global _cor
    _cor = _cor or g.Correlator()
    seed, lab, adv = job
    rng = np.random.default_rng(seed)
    if lab == -1:
        return _cor(g.front_end(rng, g.cn(rng, 100000)))
    return _cor(g.spoof_window(rng, bool(lab), adv=adv))


if __name__ == "__main__":
    t = time.time()
    rng = np.random.default_rng(1)
    with Pool(3) as p:
        if sys.argv[1] == "jam":
            for name, n0, n1, seed in (("train", 2400, 1500, 11), ("val", 800, 200, 12)):
                y = np.r_[np.zeros(n0, int), np.repeat([1, 2, 3, 4], n1)]
                rng.shuffle(y)
                run_jam(p, name, seed, y, rng.uniform(-18, 30, len(y)))
            k, j = np.meshgrid([1, 2, 3, 4], JNRS)
            k = np.repeat(k.ravel(), 60)
            j = np.repeat(j.ravel(), 60)
            run_jam(p, "test", 13, np.r_[np.zeros(1500, int), k], np.r_[np.zeros(1500), j].astype(float))
        elif sys.argv[1] == "noise":
            R = np.stack(p.map(spoof, [((5, i), -1, None) for i in range(60)]))
            m = R[..., 0].max(1)
            print("largest peak over all PRNs, noise only: median %.2f, max %.2f" % (np.median(m), m.max()))
        else:
            y = np.tile([0, 1], 450)
            R = np.stack(p.map(spoof, [((21, i), int(v), None) for i, v in enumerate(y)], chunksize=10))
            np.savez(OUT / "spoof.npz", R=R, y=y)  # first 600 train, last 300 test
    print("done", time.time() - t, "s")
