"""Detect real jamming and spoofing in the small recordings shipped in samples/. Takes about 10 seconds.

python examples/demo.py        prints the result and writes demo.png
"""

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from rfi import gnss as g
from rfi.core import normalise, spectrogram
from rfi.detect import Detectors

BEST = "All statistics (anomaly)"
JAMMING = {
    "clean": "clean",
    "jam_triangular": "jammer: triangular sweep",
    "jam_tick": "jammer: tick sweep",
    "jam_narrow": "jammer: narrow sweep",
}
SPOOFING = {"spoof_before": "before the spoofer", "spoof_during": "spoofer on"}


def iq(samples):
    return samples[..., 0].astype(np.float32) + 1j * samples[..., 1].astype(np.float32)


def repetition(window, lags=1000):
    """Autocorrelation strength against time shift: a sweep jammer repeats itself, noise does not."""
    spectrum = np.abs(np.fft.fft(normalise(window), 2 * len(window))) ** 2
    acf = np.abs(np.fft.ifft(spectrum))
    return acf[:lags] / acf[0]


def main():
    data = np.load(ROOT / "samples/samples.npz")
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharey="row")

    print("JAMMING, 1 ms windows, real recordings")
    det = Detectors.load(ROOT / "models").calibrate(iq(data["calibration"]).reshape(-1, 10000))
    for ax, (key, title) in zip(axes.T, JAMMING.items()):
        windows = iq(data[key]).reshape(-1, 10000)
        alarm = det.alarms(windows)[BEST]
        print(f"  {title:28s} alarm in {alarm.sum():2d} of {len(alarm)} windows")
        top, bottom = ax
        extent = [0, 312, -5, 5]
        top.imshow(
            spectrogram(windows[0])[:, :80],
            aspect="auto",
            origin="lower",
            extent=extent,
            cmap="Blues",
            vmin=-0.5,
            vmax=2,
        )
        top.set(title=title, xlabel="time (µs)")
        shift = np.arange(1000) / 10
        bottom.plot(shift[30:], repetition(windows[0])[30:], color="#257de0", lw=1)
        bottom.set_xlabel("time shift (µs)")
        bottom.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("frequency from L1 (MHz)")
    axes[1, 0].set_ylabel("similarity with itself")
    axes[1, 0].set_ylim(0, None)
    fig.tight_layout()
    fig.savefig(ROOT / "demo.png", dpi=110)

    print("SPOOFING, one 10 ms window each, real recording")
    correlate = g.Correlator()
    for key, title in SPOOFING.items():
        peak = g.spoof_features(correlate(iq(data[key])))[0]
        verdict = "ALARM" if peak > g.SPOOF_THRESHOLD else "no alarm"
        print(f"  {title:28s} second correlation peak {peak:4.1f} (limit {g.SPOOF_THRESHOLD}): {verdict}")


if __name__ == "__main__":
    main()
