"""Sensor-independent part. Nothing here knows about GNSS.

normalise(iq)            -> zero-mean, unit-power windows
spectrogram(iq)          -> log-power image, median-removed (frequency x time)
features(iq)             -> 10 classical statistics per window
AnomalyScore             -> training-free detector: distance of the statistics from clean data
SpecCNN / cnn_logits     -> small learned detector on spectrograms (any 1-channel image)
Whitener                 -> flattens one receiver's passband using its clean data
threshold(scores, far)   -> threshold for a wanted false-alarm rate
"""

import numpy as np, torch
from torch import nn

NFFT, FRAMES = 64, 256
FEATURES = [
    "amp_kurtosis",
    "frame_power_var",
    "psd_peak_db",
    "psd_slope_db",
    "psd_entropy",
    "sk_max",
    "sk_min",
    "autocorr_peak",
    "tf_peak_db",
    "tf_top1_share",
]


def normalise(x):
    """Remove the mean and scale to unit power, so that recording level cannot give the class away."""
    x = np.asarray(x, np.complex64)
    x = x - x.mean(-1, keepdims=True)
    return x / np.sqrt((np.abs(x) ** 2).mean(-1, keepdims=True) + 1e-12)


def centre_tone_db(x):
    """Power at exactly 0 Hz relative to the whole window. normalise() deletes a tone on the centre frequency
    (and a receiver's own DC offset), so it has to be looked at separately."""
    x = np.asarray(x, np.complex64)
    return 10 * np.log10(np.abs(x.mean(-1)) ** 2 / ((np.abs(x) ** 2).mean(-1) + 1e-12) + 1e-6)


def _stft_power(x, nfft, frames):
    """Short-time power spectrum, (..., n) -> (..., nfft, frames), zero frequency in the middle."""
    hop = max(1, (x.shape[-1] - nfft) // (frames - 1))
    i = np.arange(nfft)[None] + hop * np.arange(frames)[:, None]
    w = np.hanning(nfft).astype(np.float32)
    w /= np.sqrt((w**2).sum())
    return (
        np.fft.fftshift(np.abs(np.fft.fft(x[..., i] * w, axis=-1)) ** 2, -1)
        .swapaxes(-1, -2)
        .astype(np.float32)
    )


def spectrogram(x):
    """(..., n) complex -> (..., 64, 256) float32, dB relative to the window's median."""
    s = 10 * np.log10(_stft_power(normalise(x), NFFT, FRAMES) + 1e-6)
    return np.clip((s - np.median(s, axis=(-1, -2), keepdims=True)) / 10, -3, 5).astype(np.float32)


def features(x):
    """Ten classical statistics per window, in the order of FEATURES. (..., n) complex -> (..., 10).

    Each one has a known value for pure noise and moves when a certain kind of interference is present.
    """
    x = normalise(x)
    n = x.shape[-1]
    power = np.abs(x) ** 2

    # Amplitude: noise gives 0, a constant-envelope jammer is negative, pulses are positive
    amp_kurtosis = (power**2).mean(-1) - 2
    blocks = power[..., : n // 50 * 50].reshape(*power.shape[:-1], n // 50, 50).mean(-1)
    frame_power_var = np.log(blocks.var(-1) * 50)

    # Average spectrum, without the outer 10 % where the receiver filter rolls off
    stft = _stft_power(x, 256, 2 * (n // 256) - 1)  # 50 % overlap
    frames = stft.shape[-1]
    inner = slice(26, 230)
    psd = stft.mean(-1)[..., inner]
    coarse = psd.reshape(*psd.shape[:-1], 12, 17).mean(-1)
    psd_peak_db = 10 * np.log10(psd.max(-1) / np.median(psd, -1))
    psd_slope_db = 10 * np.log10(coarse.max(-1) / coarse.min(-1))
    share = psd / psd.sum(-1, keepdims=True)
    psd_entropy = -(share * np.log(share)).sum(-1) / np.log(share.shape[-1])

    # Spectral kurtosis per frequency bin: 1 for noise, below 1 for a steady tone, above 1 for bursts
    ratio = (stft**2).sum(-1) / (stft.sum(-1) ** 2 + 1e-12)
    sk = ((frames + 1) / (frames - 1) * (frames * ratio - 1))[..., inner]

    # Autocorrelation: a sweep repeats itself, noise does not
    spectrum = np.abs(np.fft.fft(x, 2 * n, axis=-1)) ** 2
    acf = np.abs(np.fft.ifft(spectrum, axis=-1))[..., : n // 2]
    acf = acf / acf[..., :1] * (n / (n - np.arange(n // 2)))
    autocorr_peak = np.log(acf[..., 30:].max(-1))

    # Time-frequency plane: how concentrated is the energy?
    tf = _stft_power(x, NFFT, FRAMES)[..., 6:58, :]
    tf = tf.reshape(*tf.shape[:-2], -1)
    top = tf.shape[-1] // 100
    tf_peak_db = 10 * np.log10(tf.max(-1) / np.median(tf, -1))
    tf_top1_share = np.partition(tf, -top, -1)[..., -top:].sum(-1) / tf.sum(-1)

    out = [
        amp_kurtosis,
        frame_power_var,
        psd_peak_db,
        psd_slope_db,
        psd_entropy,
        sk.max(-1),
        sk.min(-1),
        autocorr_peak,
        tf_peak_db,
        tf_top1_share,
    ]
    return np.nan_to_num(np.stack(out, -1)).astype(np.float32)


class AnomalyScore:
    """Largest robust z-score over the statistics. Fitted on clean windows only."""

    def fit(self, F):
        self.m = np.median(F, 0)
        self.s = 1.4826 * np.median(np.abs(F - self.m), 0) + 1e-6
        return self

    def score(self, F):
        return np.abs((F - self.m) / self.s).max(-1)


class SpecCNN(nn.Module):
    """Four small convolution layers and a linear output; about 24,000 weights."""

    def __init__(self, classes, ch=(12, 24, 32, 48)):
        super().__init__()
        L, a = [], 1
        for i, b in enumerate(ch):
            L += [
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(),
                nn.MaxPool2d((1, 2) if i == 0 else 2),
            ]
            a = b
        self.body = nn.Sequential(*L)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(2 * a, classes))

    def forward(self, x):
        h = self.body(x[:, None])
        return self.head(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1))


@torch.no_grad()
def cnn_logits(net, S, batch=128):
    net.eval()
    return torch.cat([net(torch.from_numpy(S[i : i + batch])) for i in range(0, len(S), batch)]).numpy()


def detection_score(logits, clean=0):
    """Log-odds of 'not clean': one interference score from all class outputs."""
    o = np.delete(logits, clean, 1)
    m = o.max(1)
    return m + np.log(np.exp(o - m[:, None]).sum(1)) - logits[:, clean]


class Whitener:
    """Removes a receiver's own passband shape, learned from its clean windows (mean spectrum, 128 bins)."""

    def fit(self, X, bins=128):
        P = _stft_power(normalise(X), bins, 2 * (X.shape[-1] // bins) - 1).mean((0, 2))
        P = np.maximum(P / np.median(P), 0.05)
        self.g = (1 / np.sqrt(P)).tolist()
        return self

    def __call__(self, X):
        X = normalise(X)
        n = X.shape[-1]
        b = len(self.g)
        f = np.fft.fftfreq(n) * b + b // 2
        h = np.interp(f, np.arange(b), self.g).astype(np.float32)
        return np.fft.ifft(np.fft.fft(X, axis=-1) * h, axis=-1).astype(np.complex64)


def threshold(clean_scores, far=0.01):
    """Score that only a share `far` of the clean windows exceeds."""
    return float(np.quantile(clean_scores, 1 - far, method="higher"))
