"""Figure: the recalibration gain that was a calibration leak, and what per-state scoring shows.

Panel A: change in held-out mean WIS (seasons 2-4) from conformal recalibration, tuned on all of the
2022-23 season (leaky) or only on its weeks observed by each forecast date, for four GRU runs.
Panel B: geometric-mean WIS ratio to the organizers' reference model for each ensemble, same runs.
Reads robustness_gru_runs.csv and robustness_paired.csv (scripts/paper_robustness.py).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from imdc.config import FIGURES_DIR, METRICS_DIR

INK, MUTED, GRID = "#0b0b0b", "#6f6d66", "#e1e0d9"
LEAKY, CLEAN = "#e34948", "#2a78d6"
RUNS = {"cpu_seed0": "Main run (CPU)", "gpu_seed0": "GPU rerun 1", "gpu_seed100": "GPU rerun 2",
        "gpu_seed200": "GPU rerun 3"}
ENSEMBLES = [("three_plain", "-", "Three members"), ("three_conformal", "walk-forward", "Three, conformal"),
             ("three_size_aware", "walk-forward", "Three, size-aware"), ("four_plain", "-", "Four (SARIMAX added)"),
             ("four_conformal", "walk-forward", "Four, conformal"), ("four_size_aware", "walk-forward", "Four, size-aware")]

plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED})
tests = pd.read_csv(METRICS_DIR / "robustness_paired.csv").set_index(["run", "comparison"])
runs = pd.read_csv(METRICS_DIR / "robustness_gru_runs.csv").set_index(["run", "model", "calibration"])
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.6})

for i, run in enumerate(RUNS):
    for label, color, marker, dy in [("conformal (leaky) - plain", LEAKY, "o", -0.14),
                                     ("conformal - plain", CLEAN, "s", 0.14)]:
        d, lo, hi = tests.loc[(run, label), ["diff", "lo", "hi"]]
        ax.plot([lo, hi], [i + dy] * 2, color=color, lw=1.8, solid_capstyle="round")
        ax.plot(d, i + dy, marker, color=color, ms=7, mec="white", mew=1,
                label={LEAKY: "Tuned on all of 2022-23 (leaky)", CLEAN: "Tuned on weeks seen by the forecast date"}[color]
                if i == 0 else None)
ax.axvline(0, color=MUTED, lw=1)
ax.set_yticks(range(len(RUNS)), list(RUNS.values()))
ax.set_xlabel("Change in held-out mean WIS from\nconformal recalibration (negative = better)")
ax.set_title("A  The gain came from the leak", loc="left", fontsize=11, fontweight="bold")
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.26), ncol=1)

for j, (model, calib, _) in enumerate(ENSEMBLES):
    for k, run in enumerate(RUNS):
        bx.plot(runs.loc[(run, model, calib), "rv"], j + (k - 1.5) * 0.12, "D" if run == "cpu_seed0" else "o",
                color=INK if run == "cpu_seed0" else MUTED, ms=6, mec="white", mew=0.8,
                label={0: "Main run", 1: "GPU reruns"}.get(k) if j == 0 else None)
bx.axvline(1, color=MUTED, lw=1, ls="--")
bx.set_yticks(range(len(ENSEMBLES)), [e[2] for e in ENSEMBLES])
bx.set_xlabel("Geometric-mean WIS ratio to the organizers'\nreference model, each state equal (lower = better)")
bx.set_title("B  Conformal widening costs per-state skill", loc="left", fontsize=11, fontweight="bold")
bx.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.26), ncol=2)
for a in (ax, bx):
    a.invert_yaxis()
    a.grid(axis="x", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)
fig.savefig(FIGURES_DIR / "paper_leak.png", dpi=300, bbox_inches="tight")
print("wrote paper_leak.png")
