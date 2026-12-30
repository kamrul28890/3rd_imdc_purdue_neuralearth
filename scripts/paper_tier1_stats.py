"""Bootstrap intervals, horizon and decomposition tables behind the paper's significance claims.

Every interval is a block bootstrap over whole state-season units (104 for dengue). Weeks within a
unit are strongly dependent, so resampling them individually would make the intervals far too narrow.
Writes significance_nwis.csv and significance_paired.csv to results/metrics/ (read by
make_paper_tier1_figs.py) and prints the rest.

Run as: python scripts/paper_tier1_stats.py
"""
import numpy as np
import pandas as pd

from imdc.config import METRICS_DIR

N_BOOT = 10000
LEVELS = [50, 80, 90, 95]
ENS, CONF, SIZE = "ensemble_vincent", "ensemble_conformal", "ensemble_size_aware"
SX, SXSIZE = "ensemble_sarimax", "ensemble_sarimax_size_aware"
ALL, HELD, ORD, OUT = (1, 2, 3, 4), (2, 3, 4), (1, 3, 4), (2,)
PAIRS = [(CONF, ENS, HELD), (SIZE, ENS, HELD), (SX, ENS, HELD), (SXSIZE, ENS, HELD), (SXSIZE, SX, HELD),
         (ENS, "xgb_quantile", ALL), (ENS, "xgb_quantile", ORD), (ENS, "xgb_quantile", OUT),
         (ENS, "climatological_quantile", ALL), (ENS, "gru_negbin", ALL), (ENS, "seasonal_naive", ALL),
         (ENS, "naive", ALL), ("gru_negbin", "xgb_quantile", ORD), ("gru_negbin", "xgb_quantile", OUT),
         ("xgb_quantile", "lgbm_quantile", ALL), (ENS, "surge_template", ALL), (ENS, "surge_template", ORD),
         ("gru_wis", "gru_negbin", ALL), (SX, ENS, (4,)), (SX, ENS, (2, 3)), (SX, "xgb_quantile", ALL)]


def _read(name):
    return pd.read_csv(METRICS_DIR / name, low_memory=False)


def _units(d, models, folds):
    """model -> array (units, 3) of [sum WIS, n rows, sum cases], same unit order for every model."""
    d = d[d["fold_id"].isin(folds)]
    g = d.assign(n=1).groupby(["model", "uf", "fold_id"])[["wis", "n", "observed_value"]].sum()
    return {m: g.loc[m].to_numpy() for m in models}


def paired(d, a, b, folds, rng):
    u = _units(d, [a, b], folds)
    assert (u[a][:, 1] == u[b][:, 1]).all(), (a, b)
    x = np.column_stack([u[a][:, 0] - u[b][:, 0], u[a][:, 1]])
    s = x[rng.integers(0, len(x), (N_BOOT, len(x)))].sum(axis=1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return x[:, 0].sum() / x[:, 1].sum(), lo, hi


def leaderboard(d):
    g = d.groupby("model")
    t = pd.DataFrame({"wis": g["wis"].mean(), "nwis": g["wis"].sum() / g["observed_value"].sum()})
    for level in LEVELS:
        t[f"c{level}"] = 100 * g[f"coverage_{level}"].mean()
    o = d[d["fold_id"] != 2].groupby("model")
    t["nwis_ord"] = o["wis"].sum() / o["observed_value"].sum()
    t["wis_heldout"] = d[d["fold_id"] > 1].groupby("model")["wis"].mean()
    return t.sort_values("wis")


def main():
    rng = np.random.default_rng(42)
    extra = [_read(f) for f in ("surge_template_scored.csv", "gru_wis_cpu_scored.csv", "hierarchical_scored.csv",
                                "mechanistic_nsub_scored.csv", "climate_surge_scored.csv", "prophet_scored.csv",
                                "prophet_v2_scored.csv", "sarimax_scored.csv")]
    extra.append(_read("sarimax_v2_scored.csv").assign(model="sarimax_v2_frozen"))
    dg = pd.concat([_read("final_scored.csv"), *extra], ignore_index=True)
    lb = leaderboard(dg)
    print("=== DENGUE, all models ===\n" + lb.round(3).to_string())
    by = dg.groupby(["model", "fold_id"])
    print("\n=== WIS by season ===\n" + by["wis"].mean().unstack().loc[lb.index].round(1).to_string())
    print("\n=== nWIS by season ===\n"
          + (by["wis"].sum() / by["observed_value"].sum()).unstack().loc[lb.index].round(3).to_string())

    rows = []
    for m in [ENS, CONF, SIZE, SX, SXSIZE, "xgb_quantile", "mechanistic_traj", "climatological_quantile",
              "gru_negbin", "seasonal_naive", "naive"]:
        x = _units(dg, [m], ALL)[m]
        s = x[rng.integers(0, len(x), (N_BOOT, len(x)))].sum(axis=1)
        lo, hi = np.percentile(s[:, 0] / s[:, 2], [2.5, 97.5])
        rows.append({"model": m, "nwis": x[:, 0].sum() / x[:, 2].sum(), "lo": lo, "hi": hi})
    ci = pd.DataFrame(rows)
    ci.to_csv(METRICS_DIR / "significance_nwis.csv", index=False)
    print("\n=== normalized WIS, 95% CI ===\n" + ci.round(3).to_string(index=False))

    rows = []
    for a, b, folds in PAIRS:
        d, lo, hi = paired(dg, a, b, folds, rng)
        rows.append({"a": a, "b": b, "folds": "".join(map(str, folds)), "diff": d, "lo": lo, "hi": hi})
    pr = pd.DataFrame(rows)
    pr.to_csv(METRICS_DIR / "significance_paired.csv", index=False)
    print("\n=== paired WIS differences a - b, 95% CI ===\n" + pr.round(1).to_string(index=False))

    o = dg[dg["fold_id"] != 2]
    o = o.assign(hbin=pd.cut(o["horizon_weeks"], [15, 27, 39, 51, 67], labels=["16-27", "28-39", "40-51", "52-67"]))
    g = o.groupby(["model", "hbin"], observed=True)
    t = (g["wis"].sum() / g["observed_value"].sum()).unstack()
    print("\n=== nWIS by horizon, ordinary seasons ===\n"
          + t.loc[[ENS, SX, "gru_negbin", "gru_wis", "xgb_quantile", "climatological_quantile"]].round(3).to_string())
    for m in (ENS, CONF):
        dec = dg[dg["model"] == m].groupby("fold_id")[["dispersion", "overprediction", "underprediction"]].mean()
        print(f"\n=== WIS decomposition by season, {m} ===\n" + dec.round(0).to_string())
    c2 = dg[dg["fold_id"] == 2].groupby("model")[[f"coverage_{c}" for c in LEVELS]].mean() * 100
    print("\n=== coverage in 2023-24 ===\n" + c2.loc[[ENS, CONF, SIZE, SX, SXSIZE]].round(1).to_string())

    for name in ("chik_final_scored.csv", "city_dengue_scored.csv", "city_chikungunya_scored.csv"):
        c = _read(name)
        print(f"\n=== {name} ===\n" + leaderboard(c).round(3).to_string())
        print(c.groupby(["model", "fold_id"])["wis"].mean().unstack().round(1).to_string())


if __name__ == "__main__":
    main()
