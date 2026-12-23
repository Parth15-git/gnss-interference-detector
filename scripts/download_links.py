"""Take the first few MB of every LINKS Foundation L1 recording (CC-BY 4.0, Zenodo).
gz streams cannot be entered in the middle, so we use the start of each file."""

import json, pathlib, zlib, time, shutil, tarfile, io, numpy as np
from httprange import HttpFile, zenodo, requests

OUT = pathlib.Path(__file__).parents[1] / "data/links"
OUT.mkdir(parents=True, exist_ok=True)
SKIP = {10: 0.2, 20: 0.2}  # seconds dropped at the start
R10 = [
    14851184,
    14859381,
    14858974,
    14859295,
    14859481,
    14859867,
    14859561,
    14850872,
    14851085,
    14851574,
    14851311,
]
R20 = [14865265, 14865610, 14865508, 14866118, 14865282, 14865394]


def grab(rec, key, mb):
    f = HttpFile(zenodo(rec, key), block=2 << 20)
    d = f.read(int(mb * 1e6))
    return zlib.decompressobj(31).decompress(d)


for rec in R10 + R20:
    for fi in requests.get(f"https://zenodo.org/api/records/{rec}", timeout=60).json()["files"]:
        key = fi["key"]
        fs = 10 if rec in R10 else 20
        clean = "CLEAN" in key
        name = key.replace(".tar.gz", "").replace(".gz", "")
        dst = OUT / f"{name}.npy"
        if dst.exists():
            continue
        if shutil.disk_usage(OUT).free < 8e9:
            raise SystemExit("disk below 8 GB, stopping")
        t = time.time()
        raw = grab(rec, key, (40 if clean else 5) * (1.6 if fs == 20 else 1))
        meta = dict(record=rec, file=key, fs=fs * 1e6, licence="cc-by-4.0")
        if fs == 20:
            h = tarfile.TarInfo.frombuf(raw[:512], "utf-8", "replace")
            meta["member"] = h.name
            raw = raw[512:]
        x = np.frombuffer(raw[: len(raw) // 2 * 2], np.int8).reshape(-1, 2)[
            int(SKIP[fs] * fs * 1e6) if len(raw) > 1.2 * fs * 1e6 else 0 :
        ]
        meta["seconds"] = len(x) / fs / 1e6
        np.save(dst, x)
        dst.with_suffix(".json").write_text(json.dumps(meta))
        print(
            name,
            meta.get("member"),
            f"{meta['seconds']:.2f}s rms {x[:200000].std():.1f} clip {np.mean(np.abs(x[:200000].astype(int)) >= 127):.3f} {time.time() - t:.0f}s",
            flush=True,
        )
