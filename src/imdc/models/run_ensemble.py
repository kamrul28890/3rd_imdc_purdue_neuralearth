"""Build and score ensembles from saved per-model predictions; write final leaderboard.

Run as: KMP_DUPLICATE_LIB_OK=TRUE python -m imdc.models.run_ensemble
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import pandas as pd

from imdc.config import METRICS_DIR, QUANTILE_COLUMNS
from imdc.data.aggregate import aggregate_cases_to_state
from imdc.data.folds import get_folds
from imdc.data.loaders import load_cases
from imdc.evaluation.harness import normalized_wis
from imdc.evaluation.postprocess import SIZE_AWARE_BOUNDS, apply_conformal_widen, apply_size_aware_scale, \
    conformal_widen_factors, fit_size_aware_scale, state_burden_index
from imdc.models.ensemble import inverse_wis_weights, score_wide, vincentization, weighted_ensemble

# Fold used to calibrate ensemble weights AND the recalibrations, always walk-forward (walk_forward).
CALIB_FOLD = 1

# Ensemble members chosen by fold-1 (tuning) performance + scale-free relative-WIS, NOT by
# overall mean WIS (which is dominated by the outlier fold). The mechanistic model is loaded
# as a single-model comparison but deliberately excluded from the ensemble: adding it hurts
# both the fold-1 score and the relative-WIS on the headline folds (it is strong on raw mean
# only because of the outlier fold's magnitude).
#
# 2026-09-08: lgbm_quantile -> xgb_quantile. Found during an overnight model sweep (see
# docs/FUTURE_WORK.md Sec 6c) that XGBoost's native multi-quantile objective, on the identical
# feature set, is a clean win as a drop-in replacement for LightGBM: better on fold 1 (the
# tuning fold - wis 337.3 vs 340.8, nWIS 0.306 vs 0.309) AND on the full-aggregate metrics
# (wis 1162.2 vs 1173.4, normWIS_all 0.561 vs 0.566, normWIS_ex2024 0.375 vs 0.381; scores from before the
# December 2026 corrections, which put the swap at about 8 held-out WIS, interval including zero) - a
# single-substitution improvement validated under the same tuning-fold discipline as every other
# ensemble-composition decision here, not a search artifact (contrast with several other overnight
# findings that looked good on aggregate metrics but failed the fold-1 check). lgbm_quantile is
# still loaded below for the leaderboard's own comparison table.
MEMBERS = ["climatological_quantile", "xgb_quantile", "gru_negbin"]
# 2026-11: SARIMAX-augmented ensemble (paper Sec. "sizeaware"). The per-fold-order SARIMAX v2 is
# erratic alone but strongest exactly where the three members fail (2025-26), so as a fourth
# member under the per-quantile median it improves the median rather than just the intervals.
# Adding it lowers fold-1 (tuning) pooled WIS, 337.9 -> 327.6, so the tuning-fold rule accepts
# it; but it was tried after the organizers' validation results, so it is a post-hoc variant
# whose clean test is the frozen 2026-27 forecast, not the deployed ensemble.
SARIMAX_MEMBER = "sarimax_v2"
MEMBERS_SARIMAX = MEMBERS + [SARIMAX_MEMBER]
SCORE_COLS = ["wis", "coverage_50", "coverage_80", "coverage_90", "coverage_95"]


def walk_forward(frame: pd.DataFrame, disease: str, fit, apply) -> tuple:
    """Calibrate each fold only on calibration-fold weeks observed by that fold's training cutoff.

    The calibration fold's last 15 weeks fall after fold 2's cutoff, so tuning on the whole fold
    leaks part of the 2023 season into the fold-2 forecast. The calibration fold itself is scored
    in-sample. Returns (recalibrated frame, {fold_id: fitted parameters}).
    """
    calib, fits, parts = frame[frame["fold_id"] == CALIB_FOLD], {}, []
    for fold in get_folds(disease):
        seen = calib if fold.id == CALIB_FOLD else calib[calib["date"] <= fold.train_cutoff]
        fits[fold.id] = fit(seen.reset_index(drop=True))
        parts.append(apply(frame[frame["fold_id"] == fold.id], fits[fold.id]))
    return pd.concat(parts, ignore_index=True), fits


def conformal_recalibrate(wide: pd.DataFrame, disease: str = "dengue") -> tuple:
    """Walk-forward conformal widening. Returns (recalibrated wide frame, factors by fold)."""
    return walk_forward(wide, disease, conformal_widen_factors, apply_conformal_widen)


def size_aware_recalibrate(scored: pd.DataFrame, base_model: str, name: str, disease: str) -> tuple:
    """Size-aware (burden-scaled) recalibration of `base_model`'s scored backtest predictions.

    Burden index from state cases up to the calibration fold's training cutoff; (a, b) fitted
    walk-forward (see postprocess.fit_size_aware_scale). Returns (scored frame labelled `name`,
    params frame: one row per UF with a, b, burden_z and the resulting scale s_u, plus the fold-2
    a, b; fits by fold). The params frame's a, b use the whole calibration fold: they apply from
    fold 3 on and to the prospective forecast.
    """
    cutoff = next(f for f in get_folds(disease) if f.id == CALIB_FOLD).train_cutoff
    z = state_burden_index(aggregate_cases_to_state(load_cases(disease)), cutoff)
    base = scored[scored["model"] == base_model].drop(columns=["model"]).reset_index(drop=True)
    keep = [c for c in base.columns if c in ("disease", "uf", "date", "fold_id", "horizon_weeks",
                                               "origin_date", "observed_value") or c in QUANTILE_COLUMNS]
    wide, fits = walk_forward(base[keep], disease, lambda c: fit_size_aware_scale(c, z),
                              lambda d, fit: apply_size_aware_scale(d, z, fit["a"], fit["b"]))
    out = score_wide(wide)
    out["model"] = name
    last = fits[max(fits)]
    params = z.rename_axis("uf").reset_index().assign(
        disease=disease, base_model=base_model, a=last["a"], b=last["b"], calib_fold=CALIB_FOLD,
        burden_cutoff=cutoff.date().isoformat(), a_fold2=fits[2]["a"], b_fold2=fits[2]["b"])
    params["scale"] = (params["a"] + params["b"] * params["burden_z"]).clip(*SIZE_AWARE_BOUNDS)
    return out, params, fits


def _size_aware_line(fits: dict) -> str:
    return ", ".join(f"fold {k}: a={f['a']:.2f} b={f['b']:.2f} (calibration WIS "
                     f"{f['pooled_wis_unscaled']:.1f} -> {f['pooled_wis']:.1f})" for k, f in fits.items())


def _load_all():
    frames = []
    for f in ["baselines_scored.csv", "lgbm_scored.csv", "xgb_scored.csv", "gru_scored.csv",
              "mechanistic_scored.csv", "sarimax_v2_perfold_scored.csv"]:
        p = METRICS_DIR / f
        if p.exists():
            frames.append(pd.read_csv(p, parse_dates=["date", "origin_date"]))
    return pd.concat(frames, ignore_index=True)


def main():
    allpreds = _load_all()

    vincent_wide = vincentization(allpreds, MEMBERS)
    vincent = score_wide(vincent_wide)
    members = allpreds[allpreds["model"].isin(MEMBERS)]
    invwis_wide, weights = walk_forward(members, "dengue", lambda c: inverse_wis_weights(c, MEMBERS, CALIB_FOLD),
                                        weighted_ensemble)
    invwis = score_wide(invwis_wide)

    # Conformal recalibration of the ensemble's intervals, the submitted variant. The submitted
    # version tuned its factors on all of fold 1 for every fold, which leaked 15 weeks of 2023 into
    # fold 2; that leak, not the widening itself, produced its apparent WIS gain (see walk_forward).
    vincent_cal, cfactors = conformal_recalibrate(vincent_wide)
    vincent_cal = score_wide(vincent_cal)
    vincent_cal["model"] = "ensemble_conformal"
    pd.DataFrame({"factor": cfactors[max(cfactors)], "factor_fold2": cfactors[2]})\
        .rename_axis("interval_level").to_csv(METRICS_DIR / "conformal_factors.csv")

    # Size-aware recalibration (2026-11): the conformal factors above are fit to pooled coverage,
    # which SP/MG dominate, and over-widen low-burden states under a per-state metric such as the
    # organizers' Rv (paper Sec. "official"). This variant rescales each state's distribution by a
    # burden-dependent factor chosen on the tuning fold under a no-worse-pooled-WIS constraint.
    vincent_sa, sa_params, sa_fits = size_aware_recalibrate(vincent, "ensemble_vincent",
                                                           "ensemble_size_aware", "dengue")
    sa_params.to_csv(METRICS_DIR / "size_aware_params.csv", index=False)

    # SARIMAX-augmented ensemble: plain, conformal and size-aware, each refit walk-forward on this
    # ensemble, so each recalibration is compared on the same median.
    sx_wide = vincentization(allpreds, MEMBERS_SARIMAX).assign(model="ensemble_sarimax")
    sx = score_wide(sx_wide.drop(columns=["model"])).assign(model="ensemble_sarimax")
    sx_cal, sx_cfactors = conformal_recalibrate(sx_wide.drop(columns=["model"]))
    sx_cal = score_wide(sx_cal)
    sx_cal["model"] = "ensemble_sarimax_conformal"
    sx_sa, sx_sa_params, sx_sa_fits = size_aware_recalibrate(sx, "ensemble_sarimax",
                                                            "ensemble_sarimax_size_aware", "dengue")
    sx_sa_params.to_csv(METRICS_DIR / "size_aware_sarimax_params.csv", index=False)

    combined = pd.concat([allpreds, vincent, invwis, vincent_cal, vincent_sa, sx, sx_cal, sx_sa],
                         ignore_index=True)
    combined.to_csv(METRICS_DIR / "final_scored.csv", index=False)

    leaderboard = combined.groupby("model")[SCORE_COLS].mean().reset_index().sort_values("wis")
    leaderboard.to_csv(METRICS_DIR / "final_leaderboard.csv", index=False)
    by_fold = combined.groupby(["model", "fold_id"])["wis"].mean().unstack("fold_id")
    by_fold.to_csv(METRICS_DIR / "final_leaderboard_by_fold.csv")

    # Official challenge metric: normalized WIS (sum WIS / sum cases), reported all-folds and
    # excluding the atypical 2024 outlier (fold 2), which dominates the raw mean. This de-biases
    # the leaderboard away from high-burden states and matches how the organizers rank models.
    nwis = (
        normalized_wis(combined, by=["model"]).rename(columns={"normalized_wis": "normWIS_all"})
        .merge(
            normalized_wis(combined, by=["model"], exclude_folds=(2,))
            .rename(columns={"normalized_wis": "normWIS_ex2024"}),
            on="model",
        )
        .sort_values("normWIS_all")
    )
    nwis.to_csv(METRICS_DIR / "final_leaderboard_normalized.csv", index=False)

    fmt = lambda d: {k: {m: round(v, 2) for m, v in f.items()} for k, f in d.items()}  # noqa: E731
    print("Inverse-WIS weights by fold:", fmt(weights))
    print("Conformal widen factors by fold:", fmt(cfactors))
    print("Size-aware scale,", _size_aware_line(sa_fits))
    print("SARIMAX-augmented: conformal factors by fold:", fmt(sx_cfactors))
    print("SARIMAX-augmented: size-aware scale,", _size_aware_line(sx_sa_fits))
    print("\n=== Final leaderboard (overall mean WIS) ===")
    print(leaderboard.to_string(index=False))
    print("\n=== Official NORMALIZED WIS (sum WIS / sum cases; lower=better) ===")
    print(nwis.round(4).to_string(index=False))
    print("\n=== WIS by fold ===")
    print(by_fold.round(0).to_string())

    # SI robustness: inverse-WIS weights tuned on each fold in turn (leave-one-out sensitivity)
    print("\n=== Weight-tuning robustness (invWIS weights by tuning fold) ===")
    for tf in [1, 2, 3]:
        w = inverse_wis_weights(allpreds, MEMBERS, tuning_fold=tf)
        parts = ", ".join("{}:{:.2f}".format(k.split("_")[0], v) for k, v in w.items())
        print(f"  tune on fold {tf}: {{{parts}}}")


if __name__ == "__main__":
    main()
