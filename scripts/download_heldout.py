"""Held-out receivers for docs/test_plan_unseen_receivers.md: short pieces spread over each public recording.
Stored as int16: complex (n, 8192, 2) or real IF (n, 16384). No detector is run here."""

import sys, pathlib, json, zlib, tarfile, shutil, numpy as np, requests
from httprange import HttpFile, zenodo

OUT = pathlib.Path(__file__).parents[1] / "data/heldout"
OUT.mkdir(parents=True, exist_ok=True)
N, PIECES, PER = 8192, 40, 10
ION = "https://sdr.ion.org/"


def sj(b):
    v = np.stack([b & 15, b >> 4], 1).reshape(-1).astype(np.int16)
    return (v + 8) % 16 - 8  # two 4-bit samples per byte, low half first


def ifen(b):
    v = (b[:, None] >> np.array([0, 2, 4, 6])) & 3
    return np.array([0, 1, -2, -1], np.int16)[v.reshape(-1)] * 2 + 1  # packed 2-bit two's complement, centred


I8 = lambda b: b.astype(np.int8).astype(np.int16)
I16 = lambda b: b.view("<i2").astype(np.int16)
#  name: (url, sampling rate, bytes per 8192-window, decoder, complex?, offset of L1 from 0 Hz, bits)
S = {
    "HackRF": (ION + "HackRF/HackRF_Bands-L1.int8", 10e6, 2 * N, I8, True, 0.42e6, 8),
    "RTL-SDR": (
        ION + "RTL_SDR/RTLSDR_Bands-L1.uint8",
        2.048e6,
        2 * N,
        lambda b: b.astype(np.int16) - 128,
        True,
        0,
        8,
    ),
    "LimeSDR": (ION + "LimeSDR/LimeSDR_Bands-L1.int16", 10e6, 4 * N, I16, True, 0.42e6, 16),
    "BladeRF": (ION + "BladeRF/BladeRF_Bands-L1.int16", 10e6, 4 * N, I16, True, 0, 16),
    "IFEN SX3": (ION + "IFEN/IFEN_Bands-L1.stream", 20.48e6, N // 2, ifen, False, 5.5e6, 2),
    "SiGe GN3S": (ION + "SiGe/SiGe_Bands-L1.dat", 16.368e6, 2 * N, I8, False, 4.092e6, 2),
    "SJTU": (ION + "SJTU/SJTU_Bands-L1E1.dat", 25e6, N, sj, False, 6.25e6, 4),
    "USRP 2950": (ION + "USRP/USRP_GPS_PRN30.bin", 100e6, 4 * N, I16, True, 0, 16),
    "USRP B205": (zenodo(6394603, "GPS-L1-2022-03-27.sigmf-data"), 4e6, 4 * N, I16, True, 0, 16),
}


def save(name, X, **m):
    np.savez(OUT / f"{name}.npz", x=X.astype(np.int16))
    (OUT / f"{name}.json").write_text(json.dumps(m))
    print(name, X.shape, "std %.1f" % X.std(), "values", np.unique(X).size, flush=True)


for name, (url, fs, B, dec, cx, off, bits) in S.items():
    if (OUT / f"{name}.npz").exists():
        continue
    if shutil.disk_usage(OUT).free < 8e9:
        raise SystemExit("disk below 8 GB, stopping")
    f = HttpFile(url, block=1)
    L = B * PER
    pos = np.linspace(0.005, 0.99, PIECES) * (f.size - L)
    X = [
        dec(np.frombuffer(f._get(a, a + L - 1).content, np.uint8))
        for a in (pos.astype(np.int64) // 4096 * 4096).tolist()
    ]
    X = np.concatenate(X)
    save(
        name,
        X.reshape(-1, N, 2) if cx else X.reshape(-1, 2 * N),
        fs=fs,
        cx=cx,
        offset=off,
        bits=bits,
        source=url,
    )
if not (OUT / "CTTC.npz").exists():
    r = requests.get(
        "https://sourceforge.net/projects/gnss-sdr/files/data/2013_04_04_GNSS_SIGNAL_at_CTTC_SPAIN.tar.gz/download",
        stream=True,
        timeout=90,
        headers={"User-Agent": "curl/8"},
    )
    t = tarfile.open(fileobj=r.raw, mode="r|gz")
    X = []
    for m in t:
        if m.isfile() and m.size > 1e8:
            h = t.extractfile(m)
            h.read(4 * N * 50)
            for _ in range(PIECES):
                X.append(np.frombuffer(h.read(4 * N * PER), "<i2"))
                h.read(4 * N * 20)
            break
    r.close()
    save(
        "CTTC",
        np.concatenate(X).reshape(-1, N, 2),
        fs=4e6,
        cx=True,
        offset=0,
        bits=16,
        source="gnss-sdr CTTC 2013",
    )
if not (OUT / "tag_AF18.npz").exists():
    r = requests.get(zenodo(4266994, "albatross_data.tar.gz"), stream=True, timeout=120)
    t = tarfile.open(fileobj=r.raw, mode="r|gz")
    T, cnt = {}, {}
    STEP = 15  # every 15th snapshot, first 100 per tag
    for m in t:
        p = m.name.split("/")
        if not m.isfile() or not p[-1].upper().endswith(".BIN"):
            continue
        tag = next((q for q in p if q.startswith("AF")), None)
        cnt[tag] = cnt.get(tag, 0) + 1
        if tag is None or cnt[tag] % STEP or len(T.get(tag, [])) >= 100:
            continue
        d = t.extractfile(m).read()
        h = np.frombuffer(d[:24], "<u4")
        T.setdefault(tag, []).append((h[:5].tolist(), d[24:]))
        if len(T) == 1 and len(T[tag]) == 1:
            print("first snapshot", m.name, h, len(d), flush=True)
    for tag, v in T.items():
        X = []
        for h, d in v:
            b = np.unpackbits(np.frombuffer(d, np.uint8))
            b = b[: len(b) // (2 * N) * (2 * N)]
            X.append((2 * b.astype(np.int16) - 1).reshape(-1, N, 2)[:4])
        save(
            "tag_" + tag,
            np.concatenate(X),
            fs=float(v[0][0][4]),
            cx=True,
            offset=32e3,
            bits=1,
            source="zenodo 4266994",
        )
