"""Curve-alignment "surge template" mechanistic model - a second, structurally different
alternative to the raw historical-trajectory bootstrap in mechanistic.py.

Motivated by the "LNCC SURGE" team's approach in this same challenge (see docs/FUTURE_WORK.md
Sec 6b) - reviewed for the underlying idea, not their code (which was not read). Their technique,
reimplemented independently here: smooth each historical season's curve, circular-shift it so its
peak aligns with a common reference week, average the aligned/peak-normalized curves into one
"template" shape, then forecast a new season as a stochastic (peak-week offset, gain factor) draw
applied to that template.

This is a genuinely different modeling assumption from mechanistic.py's base bootstrap: that
model treats each historical season's *whole idiosyncratic shape* as an equally valid sample of
what next season could look like. This model instead assumes there IS one typical seasonal shape,
and that seasons mostly differ in WHEN they peak and HOW BIG they get - closer to "single curve +
noise" than "resample among curves." Whether that assumption holds (i.e. whether this beats the
base model) is an empirical question this file's own backtest answers.

Subclasses MechanisticTrajectoryModel to reuse its leakage-safe season-trajectory extraction
(_state_incidence, fit()'s (uf) -> (n_seasons, SEASON_LEN) matrix) and its NegBinom observation
layer (_alpha) - only fit()'s post-processing and predict() differ.

Result (corrected data, December 2026): the lowest mean WIS of any single model (1170, against 1232 for the median ensemble),
owing to the 2023-24 epidemic; it is worse than the ensemble in ordinary seasons. Added as a fourth member it lowers held-out
WIS by 44 (95% interval -96 to 3) but worsens the per-state ratio, so it is reported standalone and is not a member.
See results/metrics/interventions.csv.
"""
import numpy as np
import pandas as pd
from scipy.stats import nbinom

from imdc.features.panel import INCIDENCE_SCALE, state_population
from imdc.models.mechanistic import MechanisticTrajectoryModel, SEASON_LEN, season_week_from_date

_MIN_LOG_GAIN_STD = 0.1  # floor so a state with 2-3 near-identical historical seasons doesn't
                          # collapse to a near-zero-width, overconfident gain distribution


class SurgeTemplateModel(MechanisticTrajectoryModel):
    name = "surge_template"

    def fit(self, train_df, fold) -> "SurgeTemplateModel":
        super().fit(train_df, fold)
        self._templates = {}
        self._peak_offsets = {}
        self._log_gain_mu = {}
        self._log_gain_sigma = {}
        for uf, traj in self._trajectories.items():
            peak_idx = np.argmax(traj, axis=1)
            peak_val = np.max(traj, axis=1)
            valid = peak_val > 0
            if valid.sum() < 2:
                continue
            traj, peak_idx, peak_val = traj[valid], peak_idx[valid], peak_val[valid]

            ref_idx = int(np.round(np.median(peak_idx)))
            aligned = np.vstack([np.roll(traj[i], ref_idx - peak_idx[i]) for i in range(len(traj))])
            normed = aligned / peak_val[:, None]
            template = normed.mean(axis=0)

            log_gain = np.log(peak_val)
            self._templates[uf] = (template, ref_idx)
            self._peak_offsets[uf] = peak_idx - ref_idx
            self._log_gain_mu[uf] = float(np.mean(log_gain))
            self._log_gain_sigma[uf] = max(float(np.std(log_gain)), _MIN_LOG_GAIN_STD)
        return self

    def predict(self, target_grid, quantile_levels=None):
        quantile_levels = quantile_levels or self.quantile_levels
        rng = np.random.default_rng(self.seed)
        pop = state_population()
        ymin, ymax = pop["year"].min(), pop["year"].max()

        rows = []
        grid = target_grid.copy()
        grid["date"] = pd.to_datetime(grid["date"])
        grid["season_week"] = [season_week_from_date(d) for d in grid["date"]]

        for uf, gg in grid.groupby("uf"):
            tmpl = self._templates.get(uf)
            if tmpl is None:
                continue
            template, _ref_idx = tmpl
            offsets = self._peak_offsets[uf]
            mu_log, sigma_log = self._log_gain_mu[uf], self._log_gain_sigma[uf]

            offset_draws = rng.choice(offsets, size=self.n_boot)
            gain_draws = np.exp(rng.normal(mu_log, sigma_log, size=self.n_boot))
            synth = np.vstack([gain_draws[b] * np.roll(template, offset_draws[b]) for b in range(self.n_boot)])

            pmap = pop[pop["uf"] == uf].set_index("year")["population"]
            for _, row in gg.iterrows():
                sw = int(row["season_week"])
                if sw < 1 or sw > SEASON_LEN:
                    continue
                inc_draws = synth[:, sw - 1]
                year = min(max(int(row["date"].year), ymin), ymax)
                popn = pmap.get(year, pmap.iloc[-1])
                mu = np.maximum(inc_draws * popn / INCIDENCE_SCALE, 1e-6)
                r = 1.0 / self._alpha
                p = r / (r + mu)
                count_draws = nbinom.rvs(r, p, random_state=rng)
                qs = np.maximum(0.0, np.sort(np.quantile(count_draws, quantile_levels)))
                for tau, v in zip(quantile_levels, qs):
                    rows.append({"uf": uf, "date": row["date"], "quantile_level": tau, "predicted_value": v})
        return pd.DataFrame(rows)
