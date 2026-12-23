"""Checks with known answers. Run: pytest"""

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from rfi import core as c
from rfi import gnss as g
from rfi.detect import Detectors
from rfi.selfwhite import SelfWhitened, max_lag_for


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("prn, octal", [(1, 0o1440), (2, 0o1620), (19, 0o1633), (32, 0o1712)])
def test_first_ten_chips_match_the_gps_specification(prn, octal):
    bits = "".join("1" if chip < 0 else "0" for chip in g.CODES[prn - 1][:10])
    assert int(bits, 2) == octal


def test_statistics_of_pure_noise(rng):
    F = dict(zip(c.FEATURES, c.features(g.cn(rng, 200, 10000)).mean(0)))
    assert abs(F["amp_kurtosis"]) < 0.05
    assert abs(F["frame_power_var"]) < 0.1
    assert F["sk_max"] < 3


def test_statistics_do_not_depend_on_level(rng):
    x = g.jam_window(rng, "chirp", 10.0)
    assert np.allclose(c.features(x), c.features(37 * x), rtol=2e-2, atol=2e-2)


def test_correlator_finds_the_right_satellite(rng):
    x = g.cn(rng, 100000) + g.satellite(rng, 100000, prn=7, cn0=45, dopp=1500, delay_chips=300.0)
    R = g.Correlator()(x)
    assert R[:, 0].argmax() == 6
    assert R[6, 2] == 1500
    assert abs(R[6, 3] - 723) < 1


def test_second_copy_of_a_satellite_raises_the_spoofing_alarm(rng):
    x = g.cn(rng, 100000) + g.satellite(rng, 100000, 7, 45, 1500, 300.0)
    correlate = g.Correlator()
    assert g.spoof_features(correlate(x))[0] < g.SPOOF_THRESHOLD
    x = x + g.satellite(rng, 100000, 7, 45, 500, 700.0)
    assert g.spoof_features(correlate(x))[0] > g.SPOOF_THRESHOLD


def test_theory_threshold_on_noise_and_tone(rng):
    test = SelfWhitened(max_lag_for(10e6), trials=2000)
    assert test(g.cn(rng, 500, 8192))[0].mean() < 0.04
    tone = np.exp(2j * np.pi * 0.123 * np.arange(8192))
    assert test(g.cn(rng, 20, 8192) + tone)[0].all()


def test_real_samples():
    data = np.load(ROOT / "samples/samples.npz")
    w = lambda k: (data[k][:, 0] + 1j * data[k][:, 1].astype(np.float32)).reshape(-1, 10000)
    det = Detectors.load(ROOT / "models").calibrate(w("calibration"))
    alarm = lambda k: det.alarms(w(k))["All statistics (anomaly)"].mean()
    assert alarm("clean") < 0.2
    assert min(alarm(k) for k in ("jam_triangular", "jam_tick", "jam_narrow")) == 1
