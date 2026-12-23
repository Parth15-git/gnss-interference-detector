"""GNSS-specific part: GPS L1 C/A codes, IQ simulator, correlation-peak statistics."""

import numpy as np
from scipy.signal import firwin2, fftconvolve

FS = 10e6
RC = 1.023e6
L1 = 1575.42e6
JAM = ["clean", "tone", "chirp", "noise", "pulsed"]
# G2 shift-register taps for PRN 1-32 (IS-GPS-200)
# fmt: off
_TAPS = [
    (2, 6), (3, 7), (4, 8), (5, 9), (1, 9), (2, 10), (1, 8), (2, 9),
    (3, 10), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (8, 9), (9, 10),
    (1, 4), (2, 5), (3, 6), (4, 7), (5, 8), (6, 9), (1, 3), (4, 6),
    (5, 7), (6, 8), (7, 9), (8, 10), (1, 6), (2, 7), (3, 8), (4, 9),
]
# fmt: on


def ca_code(prn):
    """The 1023 chips (+1/-1) of one GPS satellite's C/A code."""
    g1 = np.ones(10, int)
    g2 = np.ones(10, int)
    a, b = _TAPS[prn - 1]
    c = np.empty(1023, np.int8)
    for i in range(1023):
        c[i] = 1 - 2 * (g1[9] ^ g2[a - 1] ^ g2[b - 1])
        f1 = g1[2] ^ g1[9]
        f2 = g2[1] ^ g2[2] ^ g2[5] ^ g2[7] ^ g2[8] ^ g2[9]
        g1 = np.r_[f1, g1[:-1]]
        g2 = np.r_[f2, g2[:-1]]
    return c


CODES = np.stack([ca_code(p) for p in range(1, 33)])


def cn(rng, *shape):
    """Complex Gaussian noise with unit power."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64) / np.sqrt(2)


def satellite(rng, n, prn, cn0, dopp, delay_chips, fs=FS):
    """One C/A signal scaled for unit-power complex noise over bandwidth fs."""
    t = np.arange(n) / fs
    rate = RC * (1 + dopp / L1)
    k = t * rate + delay_chips
    bit = 1 - 2 * (((k // 1023) + rng.integers(20)) // 20 % 2 * rng.integers(2))
    return (
        np.sqrt(10 ** (cn0 / 10) / fs)
        * CODES[prn - 1][k.astype(int) % 1023]
        * bit
        * np.exp(2j * np.pi * (dopp * t + rng.random()))
    ).astype(np.complex64)


def sky(rng, n, offset=0.0, prns=None, cn0=None):
    """Sum of several satellites, plus the parameters (PRN, C/N0, Doppler, delay) of each."""
    prns = rng.choice(32, rng.integers(5, 12), False) + 1 if prns is None else prns
    par = [
        (
            p,
            rng.uniform(33, 50) if cn0 is None else cn0 + rng.normal(0, 0.7),
            offset + rng.uniform(-4500, 4500),
            rng.uniform(0, 1023),
        )
        for p in prns
    ]
    return sum(satellite(rng, n, *q) for q in par), par


def front_end(rng, x):
    """Random receiver: passband shape, DC, spur, 8-bit (or fewer) quantisation with random gain."""
    f = np.linspace(0, 1, 9)
    edge = rng.uniform(0.75, 1.1)
    g = 10 ** (np.cumsum(rng.normal(0, 0.35, 9)) / 20) / (
        1 + np.exp(np.clip((f - edge) * rng.uniform(15, 60), -50, 50))
    )
    h = firwin2(63, f, g).astype(np.complex64) * np.exp(2j * np.pi * rng.uniform(-0.03, 0.03) * np.arange(63))
    y = fftconvolve(x, h.astype(np.complex64), "same")
    y = y / np.sqrt((np.abs(y) ** 2).mean())
    y = y + 10 ** (rng.uniform(-50, -15) / 20) * np.exp(2j * np.pi * rng.random())
    a = rng.uniform(6, 45)
    return (np.clip(np.round(y.real * a), -127, 127) + 1j * np.clip(np.round(y.imag * a), -127, 127)).astype(
        np.complex64
    )


def jammer(rng, kind, n, fs=FS):
    """Unit-average-power interference waveform of a random member of the family."""
    t = np.arange(n) / fs
    if kind == "tone":
        x = sum(
            rng.uniform(0.3, 1) * np.exp(2j * np.pi * (rng.uniform(-4e6, 4e6) * t + rng.random()))
            for _ in range(rng.integers(1, 4))
        )
        if rng.random() < 0.4:
            fm = rng.uniform(1e3, 5e4)
            x = x * np.exp(1j * rng.uniform(0.5, 8) * np.sin(2 * np.pi * fm * t))
        elif rng.random() < 0.4:
            x = x * (1 + rng.uniform(0.3, 0.95) * np.sin(2 * np.pi * rng.uniform(1e3, 5e4) * t))
    elif kind == "chirp":
        T = 10 ** rng.uniform(np.log10(5e-6), np.log10(3e-4))
        bw = rng.uniform(1e6, 2.4e7)
        fc = rng.uniform(-3e6, 3e6)
        u = (t / T + rng.random()) % 1
        s = rng.choice(["saw", "tri", "tick"])
        if s == "saw":
            v = u if rng.random() < 0.5 else 1 - u
        elif s == "tri":
            v = 1 - np.abs(2 * u - 1)
        else:
            k = rng.uniform(0.6, 0.95)
            v = np.where(u < k, u / k, (1 - u) / (1 - k))  # slow up, fast back
        f = fc + bw * (v - 0.5)
        x = np.exp(2j * np.pi * np.cumsum(f) / fs)
        x = x / (1 + (np.abs(f) / (fs / 2 * rng.uniform(0.85, 1.05))) ** 16)  # outside the band: filtered
    elif kind == "noise":
        b = rng.uniform(0.05, 0.7)
        h = np.convolve(np.ones(1), firwin2(129, [0, b * 0.9, min(b * 1.1, 1), 1], [1, 1, 0, 0]))
        x = fftconvolve(cn(rng, n), h.astype(np.complex64), "same") * np.exp(
            2j * np.pi * rng.uniform(-(1 - b), 1 - b) * fs / 2 * t
        )
    else:
        T = 10 ** rng.uniform(-5, -3.3)
        d = rng.uniform(0.03, 0.5)
        on = ((t / T + rng.random()) % 1) < d
        c = np.exp(2j * np.pi * rng.uniform(-3e6, 3e6) * t) if rng.random() < 0.5 else cn(rng, n)
        x = on * c
    return (x / np.sqrt((np.abs(x) ** 2).mean() + 1e-9)).astype(np.complex64)


def jam_window(rng, kind, jnr=None, n=10000):
    """Simulated receiver window: noise, satellites and, unless kind is 'clean', a jammer at `jnr` dB."""
    x = cn(rng, n) + sky(rng, n)[0]
    if kind != "clean":
        x = x + 10 ** (jnr / 20) * jammer(rng, kind, n)
    return front_end(rng, x)


def spoof_window(rng, spoofed, n=100000, adv=None):
    """10 ms. Spoofer: 1..all of the satellites with one common C/N0, own delays and Dopplers."""
    off = rng.uniform(-3000, 3000)
    x, par = sky(rng, n, off)
    x = x + cn(rng, n)
    if spoofed:
        m = [p[0] for p in par]
        k = rng.integers(1, len(m) + 1)
        prn = list(rng.choice(m, k, False))
        if rng.random() < 0.4:
            prn += [p for p in rng.choice(32, 4, False) + 1 if p not in m]
        adv = rng.uniform(-2, 8) if adv is None else adv
        x = x + sky(rng, n, off, prn, np.mean([p[1] for p in par]) + adv)[0]
    return front_end(rng, x)


class Correlator:
    """1 ms coherent, whole window non-coherent acquisition for all 32 PRNs at 5 MHz."""

    def __init__(self, fs=5e6, span=10000, step=500):
        self.fs = fs
        self.N = N = int(fs / 1000)
        k = (np.arange(N) * RC / fs).astype(int)
        self.C = np.conj(np.fft.fft(CODES[:, k], axis=1)).astype(np.complex64)
        self.halves = (0, 500)
        self.shifts = np.arange(-span // 1000, span // 1000 + 1)
        self.guard = int(np.ceil(2.0 * fs / RC))

    def __call__(self, x10):
        from scipy import fft as F

        x = x10.reshape(-1, 2).mean(1) if x10.ndim == 1 else x10  # 10 -> 5 MHz
        x = x - x.mean()
        m = len(x) // self.N
        x = x[: m * self.N]
        t = np.arange(len(x)) / self.fs
        rows = []
        X = [
            F.fft((x * np.exp(-2j * np.pi * h * t)).astype(np.complex64).reshape(m, self.N), axis=1)
            for h in self.halves
        ]
        for c in self.C:
            P = np.concatenate(
                [
                    np.stack(
                        [(np.abs(F.ifft(np.roll(Y, -s, 1) * c, axis=1)) ** 2).mean(0) for s in self.shifts]
                    )
                    for Y in X
                ]
            )
            noise = np.median(P) / (1 - 1 / (3 * m))
            i, j = np.unravel_index(P.argmax(), P.shape)
            p1 = P[i, j] / noise
            Q = P.copy()
            Q[:, (np.arange(-self.guard, self.guard + 1) + j) % self.N] = 0
            p2 = Q.max() / noise
            f = lambda i: self.shifts[i % len(self.shifts)] * 1000 + self.halves[i // len(self.shifts)]
            rows.append((p1, p2, f(i), j * RC / self.fs))
        return np.array(rows, np.float32)  # 32 x (peak, 2nd peak, Doppler, delay)


# acq=4.2: noise-only windows gave a largest peak of 4.07 over 60 windows x 32 PRNs (make_sim.py noise)
SPOOF_FEATURES = ["max_second_peak", "n_second_peaks", "n_acquired", "mean_cn0", "cn0_spread", "max_cn0"]


# Highest second peak in 48 real clean calibration windows (scripts/evaluate_spoofing.py)
SPOOF_THRESHOLD = 4.79


def spoof_features(R, acq=4.2):
    """Statistics over all satellites from Correlator output, in the order of SPOOF_FEATURES."""
    p1, p2 = R[..., 0], R[..., 1]
    hit = p1 > acq
    n = hit.sum(-1)
    cn0 = 10 * np.log10(np.maximum(p1 - 1, 0.05) * 1000)
    mu = np.where(hit, cn0, 0).sum(-1) / np.maximum(n, 1)
    sd = np.sqrt((np.where(hit, (cn0 - mu[..., None]) ** 2, 0)).sum(-1) / np.maximum(n, 1))
    return np.stack([p2.max(-1), (p2 > acq).sum(-1), n, mu, sd, cn0.max(-1)], -1).astype(np.float32)
