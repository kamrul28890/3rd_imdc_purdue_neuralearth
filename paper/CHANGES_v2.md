# Changes from v1 to v2 of the paper

v1 is in the Git history (`paper/imdc_paper.tex` at commit `bb17e86`). v2 is a full rewrite on corrected, leak-free results. Table numbers in v2 are filled from
`results/metrics/`.

**Credit.** Eashraque Jahan Easha found the calibration leak and wrote it up on 14 December 2026, together with the shifted
climatological window, the GRU alignment, the stale feature cache and the single-week bootstrap. v2 confirms and corrects all five. The authors
should decide how the Author contributions section states this.

## Findings that changed

| v1 said | v2 says |
|---|---|
| Conformal recalibration cut mean WIS by 6.2% (1234 to 1162) and made the ensemble the best model. | That gain was a leak. The factors were tuned on all of 2022-23, which ended 15 weeks after the 2023-24 forecast date. Leak-free, the held-out change is -3.4 WIS (95% interval -15 to 7), and per-state skill is 7% worse. |
| The key differences are statistically significant. | v1's paired intervals resampled single weeks although the text said state-seasons. With state-seasons, only some comparisons exclude zero: the ensemble against the seasonal-naive and naive baselines, against XGBoost in ordinary seasons (better) and in 2023-24 (worse). |
| The size-aware rule serves both metrics. | It helped in the main GRU run and in none of three reruns. |
| Adding SARIMAX improves the median. | It lowers held-out WIS in all four runs, but every pooled interval includes zero. |
| Added complexity did not improve forecasts. | Mixed. Shallower trees and the quantile-loss GRU improved held-out scores with intervals below zero. Five of nine changes were no larger than the spread between GRU runs. |
| Only XGBoost is worse than the seasonal-naive baseline in some states. | The mechanistic model is too. |
| City forecasting is substantially harder. | True for chikungunya (nWIS 0.87 against 0.73). For dengue, cities and states are alike (0.60 against 0.61), but city intervals cover less. |

## Factual corrections

- Chikungunya in 2024: 262,093 cases in the 26 states, not 422,000.
- de Souza et al. 2023 do not say that chikungunya is more regular than dengue. The claim is removed.
- The uncited claim that El Nino drove the 2023-24 surge is removed.
- The Infodengue reference (Codeco 2018) had the wrong journal. The Barbados reference (Lowe 2018) was listed and never cited; it is now cited.
- SI: the GRU was trained for 30 epochs, not 40.
- The largest El Nino effect in the North is in Rondonia (1.18), not Amazonas (1.17).

## New material

- Results section on the leak, with a new figure; four GRU runs throughout; table of nine tested changes with intervals;
  regenerated 2026-27 forecast for comparison (0.98 million against 1.09 million submitted, which stands).
- Methods: date rules, block bootstrap, and a section that lists the corrections to earlier versions.
- Nine references: bouthillier2021, bosse2023, kapoor2023, kunsch1989, lichtendahl2013, lowe2018, ratcliff1979, ray2023, rumack2022.

## Removed

- The worked example of a widened interval, the per-state-factor result and the "recalibrating the GRU alone" figure, which
  rested on the leaky factors. The history of the climate and settings tests moved to the SI (S4 Text).

## Updated with v2

- S5 Table: the four models deleted early were rebuilt from notes and scored on the corrected data
  (`scripts/rerun_discarded_models.py`). Random forest 1238 (was 1303), Chronos 1423 (1467), Holt-Winters 2443 (1525) and
  12238 (1969). These are new versions, not reproductions. v1's note that the random forest was worse than boosting on every measure
  no longer holds: it now beats LightGBM but not XGBoost.
- Slides (`imdc_presentation_v2`), both reports (`reports/*_v2`) and the data-audit notebooks use the data through 21 June 2026.
- The first versions of the paper, slides and reports, and the working notes for the first manuscript, were removed from the
  repository. They remain in the history at commit `bb17e86`. The logs that stay in `docs/` carry a dated note at the top.
- "All authors read and approved the final manuscript" is commented out in v2 until every author has approved it.

## Known limits

- Ensemble membership was chosen on the whole 2022-23 season (stated in Limitations).
