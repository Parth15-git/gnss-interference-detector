"""Ready-to-use jamming detector: complex IQ windows at 10 MHz in, scores and alarms out.

det = Detectors.load("models")
det.calibrate(clean_windows)      # clean data from YOUR receiver; the shipped thresholds rarely fit another one
scores = det.scores(windows)      # {detector name: one score per window}, higher = more suspicious
alarms = det.alarms(windows)      # the same, compared with the thresholds
"""

import json
import pathlib
import pickle

import numpy as np
import torch

from . import core as c

TYPES = ["clean", "tone", "chirp", "noise", "pulsed"]
J = c.FEATURES.index


class Detectors:
    """All jamming detectors behind one interface.

    net: CNN, forest: random forest (optional), an: anomaly score, thr: thresholds, wh: optional whitener
    """

    def __init__(self, forest, net, an=None, thr=None, wh=None):
        self.forest, self.net, self.an, self.thr, self.wh = forest, net, an, thr, wh

    @classmethod
    def load(cls, folder):
        """Read the CNN and the default calibration. forest.pkl is used only if scripts/train.py has made it."""
        folder = pathlib.Path(folder)
        net = c.SpecCNN(len(TYPES))
        net.load_state_dict(torch.load(folder / "cnn.pt", weights_only=True))
        forest = None
        if (folder / "forest.pkl").exists():
            with open(folder / "forest.pkl", "rb") as f:
                forest = pickle.load(f)  # only ever load a file you made yourself: pickles can run code
        det = cls(forest, net)
        if (folder / "calibration.json").exists():
            saved = json.loads((folder / "calibration.json").read_text())
            det.an = c.AnomalyScore()
            det.an.m, det.an.s = np.array(saved["m"]), np.array(saved["s"])
            det.thr = saved["thr"]
            if saved.get("wh"):
                det.wh = c.Whitener()
                det.wh.g = saved["wh"]
        return det

    def raw(self, X):
        """Everything the scores are made of: statistics, CNN outputs, share of power at 0 Hz."""
        tone = c.centre_tone_db(X)
        X = self.wh(X) if self.wh else X
        return c.features(X), c.cnn_logits(self.net, c.spectrogram(X)), tone

    def scores(self, X=None, raw=None):
        F, logits, *tone = raw if raw is not None else self.raw(X)
        sk = np.log(np.maximum(F[:, [J("sk_max"), J("sk_min")]], 1e-3))
        out = {
            "PSD peak": F[:, J("psd_peak_db")],
            "Spectral kurtosis": np.abs(sk).max(1),
            "Autocorrelation": F[:, J("autocorr_peak")],
            "All statistics (anomaly)": self.an.score(F),
        }
        if self.forest is not None:
            out["Random forest"] = 1 - self.forest.predict_proba(F)[:, 0]
        out["CNN"] = c.detection_score(logits)
        if tone:
            out["Centre-frequency tone"] = tone[0]
        return out

    def calibrate(self, X=None, raw=None, far=0.01, whiten=False):
        """Set every threshold so that a share `far` of these clean windows would raise an alarm."""
        if whiten:
            self.wh = c.Whitener().fit(X)
        raw = raw if raw is not None else self.raw(X)
        self.an = c.AnomalyScore().fit(raw[0])
        self.thr = {k: c.threshold(s, far) for k, s in self.scores(raw=raw).items()}
        return self

    def alarms(self, X=None, raw=None):
        return {k: s > self.thr[k] for k, s in self.scores(X, raw).items()}

    def save_calibration(self, path):
        saved = dict(
            m=self.an.m.tolist(), s=self.an.s.tolist(), thr=self.thr, wh=self.wh.g if self.wh else None
        )
        pathlib.Path(path).write_text(json.dumps(saved))
