"""Self-whitened interference test: false-alarm rate set by theory (white noise), not by a clean recording.
Works on any complex time series; nothing GNSS-specific except the caller's choice of max_lag."""

import numpy as np

N = 8192
STATS = ["line", "repetition", "pulsing", "kurtosis"]


def to_complex(x, meta):
    """Stored integers -> complex windows. Real IF is turned into its positive-frequency half (no filter needed)."""
    x = np.asarray(x, np.float32)
    if meta["cx"]:
        return x[..., 0] + 1j * x[..., 1], meta["fs"], meta["offset"]
    X = np.fft.fft(x, axis=-1)[..., : x.shape[-1] // 2]
    X[..., 0] = 0  # drops DC; band 0..fs/2
    z = np.fft.ifft(np.fft.fftshift(X, axes=-1), axis=-1)  # centre (fs/4) moved to 0 Hz
    return z.astype(np.complex64) * 2, meta["fs"] / 2, meta["offset"] - meta["fs"] / 4


def smooth_spectrum(P, seg=128, width=9):
    """Smooth spectrum of each window: segment averages, then a running median that ignores narrow lines."""
    n = P.shape[-1]
    Q = P.reshape(*P.shape[:-1], n // (n // (2 * seg)), n // (2 * seg))
    m = np.median(Q, -1)  # median over 32 fine bins
    pad = np.concatenate([m[..., -(width // 2) :], m, m[..., : width // 2]], -1)
    s = np.median(np.lib.stride_tricks.sliding_window_view(pad, width, axis=-1), -1)
    return np.maximum(s, 1e-3 * np.median(s, -1, keepdims=True))


def whiten(x, on=True):
    """Spectrum of each window with its own smooth shape divided out; narrow lines survive."""
    x = x - x.mean(-1, keepdims=True)
    X = np.fft.fft(x, axis=-1)
    if on:
        s = np.log(smooth_spectrum(np.abs(X) ** 2))
        k = s.shape[-1]
        n = x.shape[-1]
        q = (np.arange(n) + 0.5) * k / n - 0.5
        i = np.floor(q).astype(int)
        w = (q - i).astype(np.float32)
        X = X * np.exp(-0.5 * ((1 - w) * s[..., i % k] + w * s[..., (i + 1) % k]))
    X[..., :2] = 0
    X[..., -1:] = 0
    return X / np.sqrt((np.abs(X) ** 2).mean(-1, keepdims=True))


def statistics(x, max_lag, on=True):
    """Four statistics per window, in the order of STATS. `on` switches the whitening step."""
    X = whiten(x, on)
    n = X.shape[-1]
    P = np.abs(X) ** 2
    y = np.fft.ifft(X, axis=-1) * np.sqrt(n)

    # A filtered receiver uses only part of the band, which leaves fewer independent samples
    segments = np.median(P.reshape(*P.shape[:-1], 256, n // 256), -1)
    occupied = np.sqrt(segments.mean(-1) ** 2 / (segments**2).mean(-1))

    line = P.max(-1)
    acf = np.abs(np.fft.ifft(P, axis=-1)) * np.sqrt(n)
    repetition = acf[..., 40:max_lag].max(-1) * occupied

    # Blocks of 64 samples; the first and last four are dropped, as whitening piles up energy at the ends
    blocks = y.reshape(*y.shape[:-1], n // 64, 64)[..., 4:-4, :]
    pulsing = (np.abs(blocks) ** 2).mean(-1).std(-1) * 8 * occupied

    S = np.abs(np.fft.fft(blocks * np.hanning(64), axis=-1)) ** 2
    m = n // 64 - 8
    kurtosis = ((m + 1) / (m - 1) * (m * (S**2).sum(-2) / S.sum(-2) ** 2 - 1)).max(-1)
    return np.stack([line, repetition, pulsing, kurtosis], -1)


class SelfWhitened:
    """Alarm if the smallest of four p-values is below a level set on white noise (total false-alarm rate `far`)."""

    LINE_FLOOR = 0.01  # a line must hold 1 % (-20 dB) of the power

    def __init__(self, max_lag, far=0.01, on=True, trials=20000, seed=0):
        rng = np.random.default_rng(seed)
        self.max_lag, self.on, T = max_lag, on, []
        for _ in range(trials // 100):
            T.append(
                statistics(
                    (rng.standard_normal((100, N)) + 1j * rng.standard_normal((100, N))).astype(np.complex64),
                    max_lag,
                    on,
                )
            )
        self.null = np.sort(np.concatenate(T), 0)
        u = self.pvalues(np.concatenate(T))
        self.level = np.quantile(u.min(-1), far)

    def pvalues(self, S):
        return np.stack(
            [
                1 - np.searchsorted(self.null[:, k], S[..., k], "left") / (len(self.null) + 1)
                for k in range(S.shape[-1])
            ],
            -1,
        )

    def __call__(self, x):
        S = np.concatenate([statistics(x[i : i + 100], self.max_lag, self.on) for i in range(0, len(x), 100)])
        a = self.pvalues(S) <= self.level
        a[..., 0] &= S[..., 0] / N > self.LINE_FLOOR
        return a.any(-1), a, S


def max_lag_for(fs):
    """Longest repetition looked for: below 1 ms, so that the GPS code does not count as interference."""
    return int(min(N // 2, 0.9e-3 * fs))
