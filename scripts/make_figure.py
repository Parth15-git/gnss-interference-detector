"""One results figure from results/*.json -> results/results.png"""

import json, pathlib, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).parents[1]
J = json.load(open(ROOT / "results/jamming.json"))
S = json.load(open(ROOT / "results/spoofing.json"))
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
C = {"All statistics (anomaly)": "#257de0", "Random forest": "#f47230", "CNN": "#00b894"}
LAB = {
    "All statistics (anomaly)": "Simple statistics (no training)",
    "Random forest": "Random forest (trained on simulation)",
    "CNN": "Small CNN (trained on simulation)",
}
plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": SUB,
        "xtick.color": SUB,
        "ytick.color": SUB,
        "axes.edgecolor": GRID,
        "font.family": "DejaVu Sans",
    }
)
fig, ax = plt.subplots(2, 2, figsize=(14.5, 9.5), facecolor="white")
ax = ax.ravel()


def style(a, t, s):
    a.set_title(t + "\n", loc="left", fontsize=12, weight="bold")
    a.text(0, 1.02, s, transform=a.transAxes, color=SUB, fontsize=9)
    a.grid(color=GRID, lw=0.8)
    a.set_axisbelow(True)
    [a.spines[k].set_visible(False) for k in ("top", "right", "left")]
    a.tick_params(length=0)


for n, c in C.items():
    ax[0].plot(
        J["jnr_grid"],
        100 * np.mean(list(J["simulated"][n]["pd"].values()), 0),
        "-o",
        color=c,
        lw=2,
        ms=6,
        mec="white",
        label=LAB[n],
    )
style(
    ax[0],
    "SIMULATED: detection against jammer strength",
    "mean of 4 jammer types, 1 ms windows, about 1 % false alarms",
)
ax[0].set(xlabel="jammer-to-noise ratio in 10 MHz (dB)", ylabel="windows detected (%)", ylim=(-3, 104))
ax[0].legend(frameon=False, fontsize=9, loc="lower right")
ks = list(J["real_A"])
ks = ["PSD peak", "Spectral kurtosis", "Autocorrelation", *C]
y = np.arange(len(ks))[::-1]
for i, (p, c, l) in enumerate(
    (
        ("real_A", "#257de0", "one threshold for all receivers (fixed in advance)"),
        ("real_B", "#f47230", "calibrated per receiver (added later)"),
    )
):
    v = [100 * J[p][k]["false_alarm_mean"] for k in ks]
    ax[1].barh(y + 0.19 - 0.38 * i, v, 0.34, color=c, label=l)
    for a, b, k in zip(y, v, ks):
        ax[1].text(
            b + 1,
            a + 0.19 - 0.38 * i,
            f"{b:.1f} %   (detects {100 * J[p][k]['pd_mean']:.0f} %)",
            va="center",
            fontsize=8.5,
            color=INK,
        )
ax[1].axvline(1, color=INK, lw=1, ls=":")
ax[1].text(1.5, 5.62, "target 1 %", fontsize=8.5, color=SUB)
ax[1].set_yticks(y, [LAB.get(k, k).split(" (")[0] for k in ks])
style(
    ax[1],
    "REAL: false alarms on unseen clean recordings",
    "in brackets: windows detected in 40 jammed recordings, all of them sweeps",
)
ax[1].set(xlabel="false alarms (% of windows, mean over 4 recordings)", xlim=(0, 100), ylim=(-1.75, 5.9))
ax[1].legend(frameon=False, fontsize=8.5, loc="lower right")
o = S["Second correlation peak"]
t = np.array(o["ss33"]["t"] + o["onset"]["t"])
s = np.array(o["ss33"]["score"] + o["onset"]["score"])
k = np.argsort(t)
th = o["real"]["threshold"]
al = s > th
ax[2].axvspan(52.5, 150, color="#f1f1f1", lw=0)
ax[2].scatter(t[~al], s[~al], s=34, color="#257de0", ec="white", label="no alarm")
ax[2].scatter(t[al], s[al], s=38, marker="D", color="#f47230", ec="white", label="alarm")
ax[2].axhline(th, color=INK, lw=1, ls=":")
ax[2].text(199, th + 0.2, "threshold", ha="right", fontsize=8.5, color=SUB)
ax[2].text(
    104,
    12.4,
    "spoofer on (from received level,\nwhich the detector never sees)",
    ha="center",
    fontsize=8.5,
    color=SUB,
)
style(
    ax[2],
    "REAL: spoofer switched on during a recording (TUNI SS-33)",
    "each point is a 10 ms snapshot; the spoofer flickers between 52.5 s and 55 s",
)
ax[2].set(xlabel="time in recording (s)", ylabel="strongest second correlation peak", ylim=(2.5, 13.6))
ax[2].legend(frameon=False, fontsize=9, loc="center right")
pdS = o["real"]["pd"]
fa = o["real"]["false_alarm"]
nm = {
    "SS17_1prn": "SS-17: 1 false satellite",
    "SS18_2prn": "SS-18: 2",
    "SS20_4prn": "SS-20: 4",
    "SS27_1prn_mp": "SS-27: 1, multipath",
    "SS28_2prn_mp": "SS-28: 2, multipath",
    "SS29_4prn_mp": "SS-29: 4, multipath",
    "SS33 55-148 s": "SS-33: all copied",
}
r = [
    ("clean: " + k.replace("SS33", "SS-33").replace("C1", "C-1").replace("C3", "C-3"), v, "#257de0")
    for k, v in fa.items()
] + [(nm[k], v, "#f47230") for k, v in pdS.items()]
y = np.arange(len(r))[::-1]
ax[3].hlines(y, 0, [100 * a[1] for a in r], color=[a[2] for a in r], lw=2)
ax[3].scatter([100 * a[1] for a in r], y, color=[a[2] for a in r], s=60, ec="white", zorder=3)
ax[3].set_yticks(y, [a[0] for a in r])
for a, b in zip(r, y):
    ax[3].text(100 * a[1] + 2.5, b, f"{100 * a[1]:.0f} %", va="center", fontsize=9)
style(
    ax[3],
    "REAL: correlation-peak test, all recordings",
    "needs a true and a false copy of the same satellite",
)
ax[3].set(xlabel="windows with an alarm (%)", xlim=(-3, 112))
fig.tight_layout(h_pad=2.5, w_pad=2.5)
fig.savefig(ROOT / "results/results.png", dpi=130)
