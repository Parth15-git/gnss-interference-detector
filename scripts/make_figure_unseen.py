"""Trade-off on unseen receivers -> results/unseen.png"""

import json, pathlib, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = pathlib.Path(__file__).parents[1] / "results"
J = json.load(open(R / "unseen.json"))
G = json.load(open(R / "unseen_diagnosis.json"))["by_group"]
INK, SUB, GRID = "#191919", "#666666", "#e6e6e6"
fig, a = plt.subplots(figsize=(9.5, 6.4))
a.axvspan(17.6, 22.6, ymin=50 / 68, color="#eef4fc", lw=0)
a.text(22.4, 104.6, "pre-set goal", ha="right", color=SUB, fontsize=9)
off = {
    "Self-whitened test": (0, -16),
    "Same, no whitening": (0, -16),
    "All statistics (anomaly)": (6, 9),
    "Kurtosis": (9, -4),
    "Goodness of fit": (9, -4),
    "CNN": (9, -4),
    "Random forest": (0, -16),
    "Spectral kurtosis": (0, -16),
}
for k, s in J["summary"].items():
    if G[k]["pd0"]["tone"] is None:
        continue
    y = 100 * np.mean(list(G[k]["pd0"].values()))
    me = k in ("Self-whitened test", "Same, no whitening")
    a.scatter(
        s["receivers_ok"],
        y,
        s=90,
        color="#f47230" if me else "#257de0",
        marker="D" if me else "o",
        ec="white",
        zorder=3,
    )
    ox, oy = off[k]
    a.annotate(
        k.split(" (")[0],
        (s["receivers_ok"], y),
        xytext=(ox, oy),
        textcoords="offset points",
        ha="left" if ox else "center",
        fontsize=9.5,
        color=INK,
    )
a.set(
    xlim=(0, 22.6),
    ylim=(40, 108),
    xlabel="unseen receivers with at most 3 % false alarms (of 22)",
    ylabel="jammers detected at equal power to the noise (%)",
)
a.set_title(
    "Unseen receivers: no detector reaches the goal\n\n",
    loc="left",
    weight="bold",
    fontsize=12.5,
    pad=14,
    color=INK,
)
a.text(
    0,
    1.02,
    "Real clean recordings; simulated tone, chirp and pulse jammers added.\nDetection counted only on receivers where false alarms stay within 3 %. \nOrange: tested here. Blue: known methods and our trained models.",
    transform=a.transAxes,
    fontsize=8.8,
    color=SUB,
)
a.grid(color=GRID)
a.set_axisbelow(True)
[a.spines[q].set_visible(False) for q in a.spines]
a.tick_params(length=0, colors=SUB)
a.xaxis.label.set_color(SUB)
a.yaxis.label.set_color(SUB)
fig.tight_layout()
fig.savefig(R / "unseen.png", dpi=130)
