"""Cut the small real samples used by examples/demo.py out of the downloaded recordings (both CC BY 4.0)."""

import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).parents[1]
LINKS, TUNI = ROOT / "data/links", ROOT / "data/tuni"


def cut(pattern, start_s, ms):
    x = np.load(next(LINKS.glob(pattern)), mmap_mode="r")
    i = int(start_s * 10e6)
    return np.asarray(x[i : i + int(ms * 1e4)])


spoof = np.load(TUNI / "SS33_delayed.npz")
before, during = np.abs(spoof["t"] - 25).argmin(), np.abs(spoof["t"] - 100).argmin()
np.savez_compressed(
    ROOT / "samples/samples.npz",
    calibration=cut("*10Mhz*CLEAN_0.npy", 0.5, 100),
    clean=cut("*10Mhz*CLEAN_0.npy", 1.8, 20),
    jam_triangular=cut("*TRI_85.npy", 0.15, 20),
    jam_tick=cut("*TICK_85.npy", 0.15, 20),
    jam_narrow=cut("*LN_85.npy", 0.15, 20),
    spoof_before=spoof["x"][before],
    spoof_during=spoof["x"][during],
)
