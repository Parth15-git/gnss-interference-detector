"""A few E1 snapshots per (signal type, power, bandwidth) from the Fraunhofer IIS Jammertest 2025 set
(outdoor recordings, Andoya; licence CC BY-NC-SA 4.0: non-commercial). Uses results/jammertest_labels.json."""

import sys, json, pathlib, shutil, collections, numpy as np, h5py
from scipy.signal import resample_poly
from httprange import ConcatHttp

ROOT = pathlib.Path(__file__).parents[1]
OUT = ROOT / "data/jammertest"
OUT.mkdir(parents=True, exist_ok=True)
R = "FelixOtt94/FraunhoferIIS_Jammertest2025"
PER = int(sys.argv[1]) if len(sys.argv) > 1 else 2
rng = np.random.default_rng(0)
for k, v in json.loads((ROOT / "results/jammertest_labels.json").read_text()).items():
    dst = OUT / (pathlib.Path(k).stem + ".npz")
    if dst.exists():
        continue
    if shutil.disk_usage(OUT).free < 8e9:
        raise SystemExit("disk below 8 GB, stopping")
    f = ConcatHttp([f"https://media.githubusercontent.com/media/{R}/master/{p}" for p in v["parts"]])
    X, Y, I = [], [], []
    with h5py.File(f, "r") as h:
        L = h["label"][:]
        e1 = np.flatnonzero(L[:, 4] == 1)
        groups = collections.defaultdict(list)
        for i in e1:
            groups[tuple(L[i, :4])].append(i)
        for lab, rows in groups.items():
            for i in np.linspace(0, len(rows) - 1, PER + 2)[1:-1].astype(int):
                b = rows[i] // 5 * 5
                d = h["data"][b : b + 5]  # one stored chunk
                for r in np.flatnonzero((L[b : b + 5, :4] == lab).all(1) & (L[b : b + 5, 4] == 1)):
                    z = d[r].reshape(-1, 2).astype(np.float32)
                    z = resample_poly(z, 10, 81, axis=0)[2:-2]  # 81 -> 10 MHz
                    X.append((z * 64).clip(-32767, 32767).astype(np.int16)[:16000])
                    Y.append(lab)
                    I.append(b + r)
    if X:
        np.savez(dst, x=np.stack(X), y=np.array(Y), row=np.array(I))
        print(dst.stem, len(X), f"{f.nbytes / 1e6:.0f} MB", flush=True)
