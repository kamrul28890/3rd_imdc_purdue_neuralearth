"""Tests for the ensembling logic: monotonicity, identity, weighting correctness."""
import numpy as np
import pandas as pd
import pytest

from scipy.stats import norm

from imdc.config import QUANTILE_COLUMNS, QUANTILE_LEVELS
from imdc.evaluation.postprocess import enforce_monotonicity
from imdc.models.ensemble import inverse_wis_weights, log_linear_pool, vincentization, weighted_ensemble


def _mk(model, uf, fold, base, observed):
    """One wide prediction row with monotone quantiles centered on `base`.

    `observed` is the actual outcome - identical across models for a given
    (uf, date, fold, horizon), since it is a grouping key, not a prediction."""
    offs = [-9, -6, -4, -2, 0, 2, 4, 6, 9]
    row = {"model": model, "uf": uf, "date": pd.Timestamp("2023-01-01"), "fold_id": fold,
           "horizon_weeks": 16, "observed_value": observed}
    for col, o in zip(QUANTILE_COLUMNS, offs):
        row[col] = base + o
    return row


@pytest.fixture
def preds():
    rows = []
    for uf, observed in [("SP", 115), ("RJ", 115)]:
        rows.append(_mk("m_a", uf, 1, 100, observed))
        rows.append(_mk("m_b", uf, 1, 120, observed))
        rows.append(_mk("m_c", uf, 1, 140, observed))
    return pd.DataFrame(rows)


def test_vincentization_is_monotone(preds):
    ens = vincentization(preds, ["m_a", "m_b", "m_c"])
    mono = enforce_monotonicity(ens)
    assert mono.attrs["frac_rows_needing_reordering"] == pytest.approx(0.0)


def test_vincentization_of_single_model_is_that_model(preds):
    ens = vincentization(preds, ["m_b"])
    only_b = preds[preds["model"] == "m_b"].set_index(["uf"])
    ens = ens.set_index("uf")
    for uf in ["SP", "RJ"]:
        for col in QUANTILE_COLUMNS:
            assert ens.loc[uf, col] == pytest.approx(only_b.loc[uf, col])


def test_vincentization_takes_per_quantile_median(preds):
    ens = vincentization(preds, ["m_a", "m_b", "m_c"]).set_index("uf")
    # median of {100,120,140}-centered rows is the m_b (120) row
    assert ens.loc["SP", "pred"] == pytest.approx(120)


def test_weighted_ensemble_equal_weights_is_mean(preds):
    w = {"m_a": 1.0, "m_b": 1.0, "m_c": 1.0}
    ens = weighted_ensemble(preds, w).set_index("uf")
    assert ens.loc["SP", "pred"] == pytest.approx(120)  # mean of 100,120,140


def test_weighted_ensemble_respects_weights(preds):
    w = {"m_a": 8.0, "m_b": 1.0, "m_c": 1.0}  # heavily weight m_a (100)
    ens = weighted_ensemble(preds, w).set_index("uf")
    assert ens.loc["SP", "pred"] < 110  # pulled toward 100


def test_vincentization_keeps_rows_with_no_observed_value():
    """Regression guard: the old implementation grouped by `observed_value` itself, which
    pandas groupby silently drops when NaN - exactly the prediction-only/forecast case (no
    ground truth exists yet). This is why submission/forecast.py used to need its own
    near-duplicate `_vincentize_wide` instead of reusing `vincentization`.
    """
    rows = []
    for uf in ["SP", "RJ"]:
        for model, base in [("m_a", 100), ("m_b", 120), ("m_c", 140)]:
            row = _mk(model, uf, fold=5, base=base, observed=np.nan)
            row["horizon_weeks"] = 16
            rows.append(row)
    preds = pd.DataFrame(rows)
    ens = vincentization(preds, ["m_a", "m_b", "m_c"])
    assert set(ens["uf"]) == {"SP", "RJ"}
    assert ens.set_index("uf").loc["SP", "pred"] == pytest.approx(120)


def _mk_lognormal_row(model, uf, fold, mu, sigma, observed):
    """A prediction row whose 9 quantiles are EXACTLY expm1(mu + sigma*z) for the canonical
    levels, i.e. a true shifted-lognormal - so `log_linear_pool`'s per-row OLS fit recovers
    (mu, sigma) exactly, making the pooled output exactly predictable in tests below."""
    row = {"model": model, "uf": uf, "date": pd.Timestamp("2023-01-01"), "fold_id": fold,
           "horizon_weeks": 16, "observed_value": observed}
    for level, col in zip(QUANTILE_LEVELS, QUANTILE_COLUMNS):
        row[col] = np.expm1(mu + sigma * norm.ppf(level))
    return row


def test_log_linear_pool_of_single_model_is_that_model():
    preds = pd.DataFrame([_mk_lognormal_row("m_a", "SP", 1, mu=5.0, sigma=0.5, observed=150)])
    ens = log_linear_pool(preds, ["m_a"]).set_index("uf")
    expected = preds.set_index("uf")
    for col in QUANTILE_COLUMNS:
        assert ens.loc["SP", col] == pytest.approx(expected.loc["SP", col], rel=1e-6)


def test_log_linear_pool_is_monotone():
    preds = pd.DataFrame([
        _mk_lognormal_row("m_a", "SP", 1, mu=5.0, sigma=0.3, observed=150),
        _mk_lognormal_row("m_b", "SP", 1, mu=5.4, sigma=0.8, observed=150),
    ])
    mono = enforce_monotonicity(log_linear_pool(preds, ["m_a", "m_b"]))
    assert mono.attrs["frac_rows_needing_reordering"] == pytest.approx(0.0)


def test_log_linear_pool_equal_weight_mu_is_precision_weighted_not_arithmetic_mean():
    """With equal weights but different sigmas, the pooled mu is a PRECISION-weighted average
    (pulled toward the sharper model's mu), not a plain arithmetic mean of the two mus - the
    defining difference from Vincentization/weighted_ensemble's order-statistic combination."""
    preds = pd.DataFrame([
        _mk_lognormal_row("sharp", "SP", 1, mu=5.0, sigma=0.2, observed=150),
        _mk_lognormal_row("wide", "SP", 1, mu=6.0, sigma=1.0, observed=150),
    ])
    ens = log_linear_pool(preds, ["sharp", "wide"]).set_index("uf")
    pooled_median = np.log1p(ens.loc["SP", "pred"])  # z=0 at the median level -> mu_pool directly
    arithmetic_mean_mu = 5.5
    assert abs(pooled_median - 5.0) < abs(pooled_median - arithmetic_mean_mu)


def test_log_linear_pool_more_weight_on_sharp_model_sharpens_pool():
    """Pooling combines precision (1/sigma^2), so up-weighting the already-sharper model should
    make the pooled distribution sharper still (narrower spread), unlike a linear mixture."""
    preds = pd.DataFrame([
        _mk_lognormal_row("sharp", "SP", 1, mu=5.0, sigma=0.2, observed=150),
        _mk_lognormal_row("wide", "SP", 1, mu=5.0, sigma=1.0, observed=150),
    ])
    equal = log_linear_pool(preds, ["sharp", "wide"], weights={"sharp": 0.5, "wide": 0.5}).set_index("uf")
    sharp_weighted = log_linear_pool(preds, ["sharp", "wide"], weights={"sharp": 0.9, "wide": 0.1}).set_index("uf")
    equal_width = equal.loc["SP", "upper_95"] - equal.loc["SP", "lower_95"]
    sharp_width = sharp_weighted.loc["SP", "upper_95"] - sharp_weighted.loc["SP", "lower_95"]
    assert sharp_width < equal_width


def test_inverse_wis_weights_favor_lower_wis():
    scored = pd.DataFrame([
        {"model": "good", "fold_id": 1, "wis": 1.0},
        {"model": "bad", "fold_id": 1, "wis": 4.0},
    ])
    w = inverse_wis_weights(scored, ["good", "bad"], tuning_fold=1)
    assert w["good"] > w["bad"]
    assert w["good"] + w["bad"] == pytest.approx(1.0)
    assert w["good"] == pytest.approx(0.8)  # (1/1)/((1/1)+(1/4)) = 0.8


def test_recalibration_ignores_weeks_after_the_forecast_date():
    """Fold 2 must not change when calibration weeks after its training cutoff change."""
    from imdc.data.folds import get_folds
    from imdc.models.run_ensemble import conformal_recalibrate

    folds = get_folds("dengue")
    cutoff = folds[1].train_cutoff
    rng = np.random.default_rng(0)
    parts = []
    for f in folds:
        dates = pd.date_range(f.target_start, f.target_end, freq="7D")
        y = rng.lognormal(4, 1, len(dates))
        d = pd.DataFrame({"uf": "SP", "date": dates, "fold_id": f.id, "observed_value": y, "pred": 50.0})
        for level, w in [(50, 10), (80, 20), (90, 30), (95, 40)]:
            d[f"lower_{level}"], d[f"upper_{level}"] = 50.0 - w, 50.0 + w
        parts.append(d)
    wide = pd.concat(parts, ignore_index=True)
    late = (wide["fold_id"] == 1) & (wide["date"] > cutoff)
    assert late.sum() == 15
    changed = wide.assign(observed_value=wide["observed_value"].where(~late, 1e6))

    a, fits_a = conformal_recalibrate(wide)
    b, fits_b = conformal_recalibrate(changed)
    pd.testing.assert_frame_equal(a[a["fold_id"] == 2].drop(columns="observed_value"),
                                  b[b["fold_id"] == 2].drop(columns="observed_value"))
    assert fits_a[2] == fits_b[2] and fits_a[3] != fits_b[3]
