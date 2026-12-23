"""10 ms snapshots spread over each Tuni2025 GPS recording (CC-BY 4.0, Zenodo), via range requests.
Source: 50 MSps interleaved BIG-ENDIAN INT16 (the readme says float32; the bytes and the file length say otherwise). Stored: 10 MSps complex as int16 pairs + original RMS."""

import json, pathlib, shutil, time, numpy as np
from scipy.signal import resample_poly
from httprange import HttpFile, zenodo, requests

OUT = pathlib.Path(__file__).parents[1] / "data/tuni"
OUT.mkdir(parents=True, exist_ok=True)
FS, MS = 50e6, 10
#            record    short name       label  spoofed PRNs      snapshots
SETS = [
    (17249727, "SS33_delayed", "delayed", "all", 60),
    (15572976, "C5", "clean", [], 24),
    (17413258, "C7", "clean", [], 24),
    (17249795, "C7_multipath", "clean", [], 24),
    (17249902, "C3", "clean", [], 24),
    (15470143, "C1", "clean", [], 24),
    (15623217, "SS17_1prn", "spoof", [1], 16),
    (15623318, "SS18_2prn", "spoof", [1, 2], 16),
    (15623460, "SS20_4prn", "spoof", [1, 2, 21, 32], 16),
    (15623799, "SS27_1prn_mp", "spoof", [1], 16),
    (15623920, "SS28_2prn_mp", "spoof", [1, 2], 16),
    (17250054, "SS29_4prn_mp", "spoof", [1, 2, 21, 32], 16),
]
for rec, name, label, prns, n in SETS:
    dst = OUT / f"{name}.npz"
    if dst.exists():
        continue
    if shutil.disk_usage(OUT).free < 8e9:
        raise SystemExit("disk below 8 GB, stopping")
    fi = [
        f
        for f in requests.get(f"https://zenodo.org/api/records/{rec}", timeout=60).json()["files"]
        if f["key"].endswith(".bin")
    ][0]
    f = HttpFile(zenodo(rec, fi["key"]), block=1)
    L = int(FS * MS / 1e3) * 4
    t0 = time.time()
    dur = f.size / 4 / FS
    ts = (np.arange(n) + 0.5) * dur / n
    X, R = [], []
    for t in ts:
        a = int(t * FS) * 4
        x = np.frombuffer(f._get(a, a + L - 1).content, ">i2").astype(np.float32).reshape(-1, 2)
        z = resample_poly(x, 1, 5, axis=0)
        r = float(np.sqrt((z**2).mean()))
        R.append(r)
        X.append(np.clip(np.round(z / r * 2000), -32767, 32767).astype(np.int16))
    np.savez(dst, x=np.stack(X), t=ts, rms=np.array(R))
    dst.with_suffix(".json").write_text(
        json.dumps(
            dict(
                record=rec,
                file=fi["key"],
                label=label,
                spoofed_prns=prns,
                fs=10e6,
                duration=dur,
                licence="cc-by-4.0",
            )
        )
    )
    print(name, f"dur {dur:.1f}s rms {np.min(R):.2e}..{np.max(R):.2e}  {time.time() - t0:.0f}s", flush=True)
