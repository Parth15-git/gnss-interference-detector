"""Look at the raw recordings: level against time and mean spectrum. Writes results/levels.png."""

import pathlib, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).parents[1]
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for col, fs in ((0, 10), (1, 20)):
    for p in sorted((ROOT / "data/links").glob(f"*_{fs}Mhz_*.npy")):
        if not any(s in p.stem for s in ("CLEAN", "_85", "_70", "_55") if fs == 10) and fs == 10:
            continue
        x = np.load(p, mmap_mode="r")
        k = int(fs * 1e3)
        n = len(x) // k
        y = np.asarray(x[: n * k]).astype(np.float32).reshape(n, k, 2)
        r = np.sqrt((y**2).mean((1, 2)))
        name = "_".join(p.stem.split("_")[-2:])
        lw = 2 if "CLEAN" in name else 0.7
        ax[0, col].plot(np.arange(n) / 1e3, r, lw=lw, label=name)
        if "CLEAN" in name:
            print(
                p.stem,
                "rms per 100 ms",
                r[: n // 100 * 100].reshape(-1, 100).mean(1).round(1),
                "clip",
                (np.abs(y) >= 127).mean().round(4),
            )
        else:
            print(
                p.stem,
                "rms first/mid/last",
                r[:20].mean().round(1),
                r[n // 2 - 10 : n // 2 + 10].mean().round(1),
                r[-20:].mean().round(1),
            )
        z = y[..., 0] + 1j * y[..., 1]
        z = z[:: max(1, n // 60)]
        S = (np.abs(np.fft.fft(z.reshape(-1, 250), axis=1)) ** 2).mean(0)
        ax[1, col].plot(
            np.fft.fftshift(np.fft.fftfreq(250, 1 / fs)), 10 * np.log10(np.fft.fftshift(S)), lw=lw
        )
    ax[0, col].set_title(f"LINKS {fs} MHz: RMS per ms")
    ax[0, col].legend(fontsize=6, ncol=2)
    ax[1, col].set_title("mean spectrum (dB)")
fig.tight_layout()
fig.savefig(ROOT / "results/levels.png", dpi=80)
