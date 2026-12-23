"""Development check of the self-whitened test on LINKS, TUNI and simulation (never on held-out receivers)."""

import sys, pathlib, json, numpy as np

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from rfi import gnss as g
from rfi.selfwhite import *

D = ROOT / "data"
det = {on: SelfWhitened(max_lag_for(10e6), on=on, trials=10000) for on in (True, False)}
cplx = lambda a: a[..., 0].astype(np.float32) + 1j * a[..., 1].astype(np.float32)


def links(p, m=300):
    x = np.load(p, mmap_mode="r")
    s = np.linspace(1_000_000 if "20M" in p.name else 500_000, len(x) - N, m).astype(int)
    return np.stack([cplx(np.asarray(x[i : i + N])) for i in s])


sets = {p.stem.split("int8_")[1]: links(p) for p in sorted((D / "links").glob("*CLEAN*.npy"))}
for n in ("C5", "C1", "C3", "SS33_delayed"):
    z = np.load(D / f"tuni/{n}.npz")
    x = cplx(z["x"])
    x = x[z["t"] < 50] if n[0] == "S" else x
    sets[n] = x[:, : 12 * N].reshape(-1, N)
rng = np.random.default_rng(5)
sets["simulated clean"] = np.stack([g.front_end(rng, g.cn(rng, N) + g.sky(rng, N)[0]) for _ in range(400)])
for on in (True, False):
    print("whitening", on, "| false alarms %: total, then", STATS)
    for n, x in sets.items():
        a, k, S = det[on](x)
        print(
            f"  {n:24s} {100 * a.mean():5.1f}  ",
            (100 * k.mean(0)).round(1),
            "medians",
            np.median(S, 0).round(2),
        )
J = [links(p, 40) for p in sorted((D / "links").glob("*.npy")) if "CLEAN" not in p.name]
r = [det[True](x)[0].mean() for x in J]
print("real LINKS jammed: mean %.3f min %.3f of %d" % (np.mean(r), min(r), len(r)))
for kind in g.JAM[1:]:
    print(
        kind,
        [
            round(
                float(
                    det[True](
                        np.stack(
                            [
                                g.front_end(rng, g.cn(rng, N) + 10 ** (j / 20) * g.jammer(rng, kind, N))
                                for _ in range(60)
                            ]
                        )
                    )[0].mean()
                ),
                2,
            )
            for j in range(-20, 11, 5)
        ],
    )
