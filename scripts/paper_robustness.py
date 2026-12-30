"""Robustness analyses behind the paper: calibration leak, GRU run-to-run variation, composition.

Writes to results/metrics/:
  robustness_gru_runs.csv    every ensemble, for each of four GRU runs, with the recalibration tuned
                             on all of season 1 ("leaky", as originally submitted) and walk-forward
  composition_sweep.csv      all 2-, 3- and 4-member ensembles, walk-forward conformal
  interventions.csv          each tested change to the deployed ensemble, by season

GRU runs: `cpu_seed0` is gru_scored.csv (the pipeline's run); gru_reruns_scored.csv holds three GPU
runs with first seeds 0, 100 and 200. The organizers' reference scores come from
data/external/platform_predictions (scripts/fetch_platform_predictions.py).

Run as: python scripts/paper_robustness.py
"""
import itertools
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd

import score_vs_reference as svr  # same folder
from imdc.config import METRICS_DIR, QUANTILE_COLUMNS
from imdc.data.folds import get_folds
from imdc.evaluation.postprocess import (
    apply_conformal_widen,
    apply_size_aware_scale,
    conformal_widen_factors,
    fit_size_aware_scale,
)
from imdc.models.ensemble import log_linear_pool, score_wide, vincentization
from imdc.models.run_ensemble import CALIB_FOLD, MEMBERS, SARIMAX_MEMBER, conformal_recalibrate, \
    size_aware_recalibrate

COLS = ["model", "uf", "date", "fold_id", "horizon_weeks", "observed_value", "wis"] + QUANTILE_COLUMNS


def _read(name):
    return pd.read_csv(METRICS_DIR / name, parse_dates=["date", "origin_date"], low_memory=False)


def _reference():
    rows = svr._score_platform()
    ref = rows[(rows["model_id"] == svr.REFERENCE_ID) & (rows["disease"] == "dengue")]
    return ref[["uf", "date", "fold_id", "wis"]].rename(columns={"wis": "ref"})


def summary(s, ref):
    by_fold = s.groupby("fold_id")["wis"].mean()
    m = s.merge(ref, on=["uf", "date", "fold_id"]).groupby(["uf", "fold_id"])[["wis", "ref"]].mean()
    lrv = np.log(m["wis"] / m["ref"])
    ordinary = s[s["fold_id"] != 2]
    out = {"wis": s["wis"].mean(), "wis_heldout": s.loc[s["fold_id"] > CALIB_FOLD, "wis"].mean(),
           "nwis": s["wis"].sum() / s["observed_value"].sum(),
           "nwis_ordinary": ordinary["wis"].sum() / ordinary["observed_value"].sum(),
           "rv": np.exp(lrv.mean()), "states_below_1": int((lrv.groupby("uf").mean() < 0).sum())}
    out |= {f"wis_fold{f}": by_fold[f] for f in by_fold.index}
    return out | {f"cov{c}": 100 * s[f"coverage_{c}"].mean() for c in (50, 80, 90, 95)}


def _leaky(wide, z):
    """Recalibrate every fold with parameters tuned on the whole calibration fold."""
    calib = wide[wide["fold_id"] == CALIB_FOLD].reset_index(drop=True)
    p = fit_size_aware_scale(calib, z)
    return (score_wide(apply_conformal_widen(wide, conformal_widen_factors(calib))),
            score_wide(apply_size_aware_scale(wide, z, p["a"], p["b"])))


def gru_runs(preds, ref):
    runs = {"cpu_seed0": _read("gru_scored.csv")}
    runs |= {r: g.drop(columns="run") for r, g in _read("gru_reruns_scored.csv").groupby("run")}
    others = preds[preds["model"] != "gru_negbin"]
    rows, scored = [], {}
    for run, gru in runs.items():
        allp = pd.concat([others, gru[COLS]], ignore_index=True)
        parts = {("gru_negbin", "-"): gru}
        for label, members in (("three", MEMBERS), ("four", MEMBERS + [SARIMAX_MEMBER])):
            wide = vincentization(allp, members).drop(columns="model")
            base = score_wide(wide)
            sized, params, _ = size_aware_recalibrate(base.assign(model=label), label, label, "dengue")
            leaky_conf, leaky_size = _leaky(wide, params.set_index("uf")["burden_z"])
            parts |= {(f"{label}_plain", "-"): base,
                      (f"{label}_conformal", "walk-forward"): score_wide(conformal_recalibrate(wide)[0]),
                      (f"{label}_size_aware", "walk-forward"): sized,
                      (f"{label}_conformal", "leaky"): leaky_conf,
                      (f"{label}_size_aware", "leaky"): leaky_size}
        for (model, calibration), s in parts.items():
            rows.append({"run": run, "model": model, "calibration": calibration} | summary(s, ref))
            scored[run, model, calibration] = s
    return pd.DataFrame(rows), scored


def paired(a, b, rng, folds=(2, 3, 4), n=10000):
    """Mean per-row WIS difference a - b with a 95% block bootstrap over state-season units."""
    m = a[["uf", "date", "fold_id", "wis"]].merge(b[["uf", "date", "fold_id", "wis"]], on=["uf", "date", "fold_id"])
    m = m[m["fold_id"].isin(folds)]
    g = (m["wis_x"] - m["wis_y"]).groupby([m["uf"], m["fold_id"]]).agg(["sum", "count"]).to_numpy()
    s = g[rng.integers(0, len(g), (n, len(g)))].sum(axis=1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return g[:, 0].sum() / g[:, 1].sum(), lo, hi


def composition(preds, ref):
    names = {"climatological_quantile": "Climatological", "xgb_quantile": "XGBoost", "gru_negbin": "GRU",
             "mechanistic_traj": "Mechanistic"}
    rows = []
    for k in (2, 3, 4):
        for sub in itertools.combinations(names, k):
            s = score_wide(conformal_recalibrate(vincentization(preds, list(sub)).drop(columns="model"))[0])
            f1 = s[s["fold_id"] == CALIB_FOLD]
            rows.append({"members": " + ".join(names[m] for m in sub)} | summary(s, ref)
                        | {"nwis_fold1": f1["wis"].sum() / f1["observed_value"].sum()})
    return pd.DataFrame(rows).sort_values("wis")


def interventions(preds, ref):
    """Each row: the plain and conformal ensemble after one change to the deployed three members."""
    clim, xgb, gru = MEMBERS
    swap = {"deployed": None,
            "XGBoost without observed climate": ("ablation_xgb_no_climate_scored.csv", xgb),
            "XGBoost shallower trees": ("ablation_xgb_holdout_tuned_scored.csv", xgb),
            "XGBoost both changes": ("ablation_xgb_combined_best_scored.csv", xgb),
            "LightGBM instead of XGBoost": ("lgbm_scored.csv", xgb),
            "pinball GRU instead of GRU": ("gru_wis_cpu_scored.csv", gru),
            "hierarchical climatology added": ("hierarchical_scored.csv", None),
            "surge template added": ("surge_template_scored.csv", None)}
    rows = []
    for label, change in swap.items():
        p = preds[preds["model"].isin(MEMBERS)]
        members = MEMBERS
        if change:
            new, old = _read(change[0]), change[1]
            p = pd.concat([p[p["model"] != old], new[COLS].assign(model="new")], ignore_index=True)
            members = [m for m in MEMBERS if m != old] + ["new"]
        rows.append((label, vincentization(p, members).drop(columns="model")))
    rows.append(("log-linear pooling", log_linear_pool(preds[preds["model"].isin(MEMBERS)], MEMBERS)
                 .drop(columns="model")))
    base = {r: score_wide(w) for r, w in (("plain", rows[0][1]), ("conformal", conformal_recalibrate(rows[0][1])[0]))}
    out = []
    for label, wide in rows:
        for r, w in (("plain", wide), ("conformal", conformal_recalibrate(wide)[0])):
            s = score_wide(w)
            d, lo, hi = paired(s, base[r], np.random.default_rng(42))
            out.append({"change": label, "recalibration": r} | summary(s, ref)
                       | {"diff_heldout": d, "lo": lo, "hi": hi})
    return pd.DataFrame(out)

def main():
    rng = np.random.default_rng(42)
    assert len(get_folds("dengue")) == 4
    ref = _reference()
    preds = pd.concat([_read(f)[COLS] for f in ("baselines_scored.csv", "xgb_scored.csv", "gru_scored.csv",
                                                "mechanistic_scored.csv", "sarimax_v2_perfold_scored.csv")])
    runs, scored = gru_runs(preds, ref)
    runs.to_csv(METRICS_DIR / "robustness_gru_runs.csv", index=False)
    tests = []
    for run in runs["run"].unique():
        get = lambda m, c="walk-forward": scored[run, m, c]  # noqa: E731
        plain, four = get("three_plain", "-"), get("four_plain", "-")
        for label, a, b in [("conformal (leaky) - plain", get("three_conformal", "leaky"), plain),
                            ("conformal - plain", get("three_conformal"), plain),
                            ("size-aware (leaky) - plain", get("three_size_aware", "leaky"), plain),
                            ("size-aware - plain", get("three_size_aware"), plain),
                            ("SARIMAX added - plain", four, plain),
                            ("SARIMAX + size-aware - SARIMAX", get("four_size_aware"), four)]:
            d, lo, hi = paired(a, b, rng)
            tests.append({"run": run, "comparison": label, "diff": d, "lo": lo, "hi": hi})
    pd.DataFrame(tests).to_csv(METRICS_DIR / "robustness_paired.csv", index=False)
    composition(preds, ref).to_csv(METRICS_DIR / "composition_sweep.csv", index=False)
    interventions(preds, ref).to_csv(METRICS_DIR / "interventions.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    for f in ("robustness_gru_runs.csv", "robustness_paired.csv", "composition_sweep.csv", "interventions.csv"):
        print(f"\n=== {f}\n" + pd.read_csv(METRICS_DIR / f).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
