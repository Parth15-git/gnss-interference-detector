"""Run the detectors on an IQ recording centred on 1575.42 MHz.

python scripts/detect.py FILE --fs 10e6 --format int8 [--clean CLEAN_FILE] [--spoof]

FILE holds interleaved I and Q samples. CLEAN_FILE is a recording without interference from the SAME receiver
and settings; it sets the thresholds. Without it the result means little.
"""

import argparse
import pathlib
import sys
from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from rfi import gnss as g
from rfi.detect import TYPES, Detectors

FORMATS = ["int8", "uint8", "int16", ">i2", "float32", "npy"]


def load(path, fs, fmt, ms, count):
    """Up to `count` windows of `ms` milliseconds, spread over the file, resampled to 10 MHz."""
    x = np.load(path, mmap_mode="r").reshape(-1) if fmt == "npy" else np.memmap(path, fmt, "r")
    size = int(fs * ms / 1e3)
    available = len(x) // 2 // size
    if available < 1:
        sys.exit(f"{path}: shorter than {ms} ms")
    ratio = Fraction(g.FS / fs).limit_denominator(1000)
    windows = []
    for i in np.unique(np.linspace(0, available - 1, min(count, available)).astype(int)):
        z = np.asarray(x[2 * i * size : 2 * (i + 1) * size]).astype(np.float32).reshape(-1, 2)
        if fmt == "uint8":
            z = z - 127.5
        if ratio != 1:
            z = resample_poly(z, ratio.numerator, ratio.denominator, axis=0)
        windows.append(z[: int(10000 * ms)])
    windows = np.stack(windows)
    return windows[..., 0] + 1j * windows[..., 1]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--fs", type=float, required=True, help="sampling rate in Hz")
    p.add_argument("--format", default="int8", choices=FORMATS)
    p.add_argument("--clean", help="clean recording from the same receiver")
    p.add_argument("--spoof", action="store_true", help="also run the slower spoofing test")
    p.add_argument("--windows", type=int, default=200)
    a = p.parse_args()

    det = Detectors.load(ROOT / "models")
    if a.clean:
        det.calibrate(load(a.clean, a.fs, a.format, 1, 1000))
    else:
        print(
            "WARNING: no --clean recording. The thresholds come from other receivers and can be badly wrong."
        )
    raw = det.raw(load(a.file, a.fs, a.format, 1, a.windows))
    for name, alarm in det.alarms(raw=raw).items():
        print(f"{name:28s} alarm in {100 * alarm.mean():5.1f} % of {len(alarm)} windows (1 ms)")
    kind = raw[1].argmax(1)
    print("CNN type:", {TYPES[i]: int((kind == i).sum()) for i in np.unique(kind)})

    if a.spoof:
        correlate = g.Correlator()
        F = g.spoof_features(np.stack([correlate(x) for x in load(a.file, a.fs, a.format, 10, 10)]))
        hits = int((F[:, 0] > g.SPOOF_THRESHOLD).sum())
        print(f"Spoofing: second copy of a satellite in {hits} of {len(F)} windows (10 ms)")


if __name__ == "__main__":
    main()
