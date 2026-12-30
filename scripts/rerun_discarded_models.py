"""Rerun the four models that were tried early and deleted: random forest, Holt-Winters (two), Chronos.

Their original code was never committed. These are re-implementations from the notes in docs/FUTURE_WORK.md
(section 6b), so the scores are new results on the corrected data, not reproductions of the old ones.
Usage: python scripts/rerun_discarded_models.py rf|hw|hw_damped|chronos   (then `merge` to print the table)
Writes results/metrics/discarded_<name>_scored.csv.
"""
import sys

import numpy as np
import pandas as pd

from imdc.config import MANDATORY_UFS, METRICS_DIR, QUANTILE_LEVELS
from imdc.data.aggregate import aggregate_cases_to_state
from imdc.data.folds import cutoff_filter, get_folds
from imdc.data.loaders import load_cases
from imdc.evaluation.harness import normalized_wis, run_backtest, score_backtest, summarize
from imdc.features.panel import build_panel
from imdc.models.xgb_quantile import XGBQuantileModel

NAMES = ["rf", "hw", "hw_damped", "chronos"]
MAX_HORIZON = 67


class CrossTreeForest:
    """Quantiles are taken over the predictions of the single trees, as in the original note."""

    def __init__(self, X, y):
        from sklearn.ensemble import RandomForestRegressor
        self.rf = RandomForestRegressor(300, min_samples_leaf=30, max_features=1 / 3, max_samples=0.2,
                                        n_jobs=10, random_state=42).fit(X.to_numpy(np.float32), y)

    def inplace_predict(self, X):
        X = X.to_numpy(np.float32)
        return np.quantile([t.predict(X) for t in self.rf.estimators_], QUANTILE_LEVELS, axis=0).T


class ForestModel(XGBQuantileModel):
    """Same panel, features and interval calibration as XGBoost; only the learner differs."""

    name = "discarded_rf"

    def fit(self, train_df, fold):
        self._fold = fold
        panel, cols = build_panel(fold, disease=self.disease)
        split = fold.train_cutoff - pd.Timedelta(weeks=self.calib_weeks)
        proper, calib = panel[panel["origin_date"] < split], panel[panel["origin_date"] >= split]
        self._booster = CrossTreeForest(proper[cols], proper["label"].to_numpy())
        self._fit_cqr(calib, cols)
        return self


class PerStateModel:
    """Case counts only: `paths(y)` maps one state's history to (MAX_HORIZON, n_draws) simulated counts."""

    def __init__(self, name, paths):
        self.name, self.paths = f"discarded_{name}", paths

    def fit(self, train_df, fold):
        self.cutoff = fold.train_cutoff
        state = aggregate_cases_to_state(cutoff_filter(load_cases("dengue"), fold.train_cutoff))
        self.q = {uf: np.maximum(np.quantile(self.paths(g.sort_values("date")["casos"].to_numpy(float)),
                                             QUANTILE_LEVELS, axis=1), 0)
                  for uf, g in state.groupby("uf") if uf in MANDATORY_UFS}
        return self

    def predict(self, target_grid, quantile_levels=None):
        rows = [(uf, d, tau, self.q[uf][j, (d - self.cutoff).days // 7 - 1])
                for uf, d in zip(target_grid["uf"], pd.to_datetime(target_grid["date"]))
                for j, tau in enumerate(QUANTILE_LEVELS)]
        return pd.DataFrame(rows, columns=["uf", "date", "quantile_level", "predicted_value"])


def holt_winters(y, **trend):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    fit = ExponentialSmoothing(np.log1p(y), seasonal="add", seasonal_periods=52, **trend).fit()
    return np.expm1(np.asarray(fit.simulate(MAX_HORIZON, repetitions=1000, error="add", random_errors="bootstrap",
                                            random_state=42)))


def chronos_paths():
    import torch
    from chronos import ChronosPipeline
    torch.manual_seed(42)
    pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-small", dtype=torch.float32,
                                           device_map="cuda" if torch.cuda.is_available() else "cpu")
    # 500 draws, in two batches so that it fits on an 8 GB GPU
    return lambda y: np.concatenate([pipe.predict(torch.tensor(y), prediction_length=MAX_HORIZON, num_samples=250)[0]
                                     for _ in range(2)]).T


def factory(name):
    if name == "rf":
        return ForestModel
    trend = {"trend": "add", "damped_trend": True} if name == "hw_damped" else {"trend": None}
    paths = chronos_paths() if name == "chronos" else lambda y: holt_winters(y, **trend)
    return lambda: PerStateModel(name, paths)


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        s = pd.concat([pd.read_csv(METRICS_DIR / f"discarded_{n}_scored.csv") for n in NAMES])
        t = summarize(s, by=["model"]).merge(normalized_wis(s, by=["model"]))
        print(t.merge(normalized_wis(s, by=["model"], exclude_folds=(2,)), on="model", suffixes=("", "_ordinary"))
              .round(3).to_string(index=False))
    else:
        folds = get_folds("dengue")
        scored = score_backtest(run_backtest(factory(sys.argv[1]), folds), folds=folds)
        assert scored.groupby("fold_id")["uf"].nunique().eq(26).all(), "missing states"
        scored.to_csv(METRICS_DIR / f"discarded_{sys.argv[1]}_scored.csv", index=False)
        print(summarize(scored, by=["model"]).round(3).to_string(index=False))
