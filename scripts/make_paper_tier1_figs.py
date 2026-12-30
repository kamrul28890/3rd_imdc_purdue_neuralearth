"""Two Tier-1 paper figures: statistical significance and robustness (horizon + decomposition)."""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from imdc.config import FIGURES_DIR, METRICS_DIR

INK, MUTED = "#0b0b0b", "#898781"
LAB = {"ensemble_conformal": "Ensemble (conformal)", "ensemble_vincent": "Ensemble (median)",
       "ensemble_size_aware": "Ensemble (size-aware)", "ensemble_sarimax": "Ensemble + SARIMAX",
       "xgb_quantile": "XGBoost", "mechanistic_traj": "Mechanistic",
       "climatological_quantile": "Climatological", "gru_negbin": "GRU",
       "seasonal_naive": "Seasonal-naive", "naive": "Naive"}
COL = {"ensemble_vincent": "#0b0b0b", "gru_negbin": "#1baf7a", "xgb_quantile": "#e34948",
       "climatological_quantile": "#2a78d6"}

PAIR_LABELS = [  # (a, b, folds) rows of significance_paired.csv, in plotting order
    ("ensemble_conformal", "ensemble_vincent", 234, "Conformal $-$ median ensemble (held-out)"),
    ("ensemble_size_aware", "ensemble_vincent", 234, "Size-aware $-$ median ensemble (held-out)"),
    ("ensemble_sarimax", "ensemble_vincent", 234, "SARIMAX added $-$ median ensemble (held-out)"),
    ("ensemble_vincent", "xgb_quantile", 1234, "Median ensemble $-$ XGBoost"),
    ("gru_negbin", "xgb_quantile", 134, "GRU $-$ XGBoost (ordinary seasons)"),
    ("xgb_quantile", "lgbm_quantile", 1234, "XGBoost $-$ LightGBM"),
    ("ensemble_vincent", "seasonal_naive", 1234, "Median ensemble $-$ seasonal-naive")]


def significance_fig():
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1]})
    ci = pd.read_csv(METRICS_DIR / "significance_nwis.csv").set_index("model").loc[list(LAB)]
    pairs = pd.read_csv(METRICS_DIR / "significance_paired.csv").set_index(["a", "b", "folds"])
    order = list(ci.sort_values("nwis").index)
    y = np.arange(len(order))
    for i, m in enumerate(order):
        p, lo, hi = ci.loc[m, ["nwis", "lo", "hi"]]
        axA.plot([lo, hi], [i, i], color=MUTED, lw=1.5)
        axA.plot(p, i, "o", color=COL.get(m, INK), markersize=6)
    axA.set_yticks(y); axA.set_yticklabels([LAB[m] for m in order], fontsize=9)
    axA.invert_yaxis(); axA.set_xlabel("Normalized WIS (95% bootstrap CI)")
    axA.set_title("A  Model skill with uncertainty", loc="left", fontsize=11, fontweight="bold")
    axA.spines[["top", "right"]].set_visible(False)

    yb = np.arange(len(PAIR_LABELS))
    for i, (a, b, folds, _) in enumerate(PAIR_LABELS):
        d, lo, hi = pairs.loc[(a, b, folds), ["diff", "lo", "hi"]]
        axB.plot([lo, hi], [i, i], color=INK, lw=1.6)
        axB.plot(d, i, "s", color="#1b6ca8", markersize=7)
    axB.axvline(0, color="#c0392b", ls="--", lw=1.2)
    axB.set_yticks(yb); axB.set_yticklabels([p[3] for p in PAIR_LABELS], fontsize=9)
    axB.invert_yaxis(); axB.set_xlabel("Paired difference in mean WIS (95% CI)")
    axB.set_title("B  Paired comparisons (left of 0 favors first)", loc="left", fontsize=11, fontweight="bold")
    axB.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "paper_significance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote paper_significance.png")


def robustness_fig():
    dg = pd.read_csv(METRICS_DIR / "final_scored.csv", low_memory=False)
    for c in ["wis", "observed_value", "fold_id", "horizon_weeks", "dispersion", "overprediction", "underprediction"]:
        dg[c] = pd.to_numeric(dg[c], errors="coerce")

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10, 4.2))
    ordn = dg[dg.fold_id != 2].copy()
    bins, labels = [15, 27, 39, 51, 67], ["16-27", "28-39", "40-51", "52-67"]
    ordn["hbin"] = pd.cut(ordn.horizon_weeks, bins, labels=labels)
    for m in ["ensemble_vincent", "gru_negbin", "xgb_quantile", "climatological_quantile"]:
        s = ordn[ordn.model == m]
        v = s.groupby("hbin", observed=True).apply(lambda x: x.wis.sum() / x.observed_value.sum(), include_groups=False)
        axA.plot(labels, [v.get(b, np.nan) for b in labels], "o-", color=COL[m], label=LAB[m], lw=2, markersize=5)
    axA.set_xlabel("Forecast horizon (weeks ahead)"); axA.set_ylabel("Normalized WIS (ordinary seasons)")
    axA.set_title("A  Skill by horizon", loc="left", fontsize=11, fontweight="bold")
    axA.legend(frameon=False, fontsize=8); axA.spines[["top", "right"]].set_visible(False)

    ec = dg[dg.model == "ensemble_vincent"]
    dec = ec.groupby("fold_id")[["dispersion", "underprediction", "overprediction"]].mean()
    x = np.arange(4)
    total = dec.sum(axis=1)
    disp, und, ov = (100 * dec / total.to_numpy()[:, None]).to_numpy().T
    axB.bar(x, disp, 0.6, label="dispersion", color="#9aa7b0")
    axB.bar(x, und, 0.6, bottom=disp, label="under-prediction", color="#c0392b")
    axB.bar(x, ov, 0.6, bottom=disp + und, label="over-prediction", color="#e1a100")
    for i, t in enumerate(total):
        axB.text(i, 101.5, f"WIS {t:,.0f}", ha="center", fontsize=8.5)
    axB.set_xticks(x); axB.set_xticklabels(["2022-23", "2023-24", "2024-25", "2025-26"], fontsize=9)
    axB.set_ylabel("Share of mean WIS (%)")
    axB.set_title("B  WIS decomposition (median ensemble)", loc="left", fontsize=11, fontweight="bold", pad=14)
    axB.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1)); axB.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "paper_robustness.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote paper_robustness.png")


if __name__ == "__main__":
    significance_fig()
    robustness_fig()
