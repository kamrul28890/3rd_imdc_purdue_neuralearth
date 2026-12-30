# Changes from imdc_paper.tex (v1) to imdc_paper_v2.tex

v1 is kept unchanged. v2 is a full rewrite on corrected, leak-free results. Table numbers in v2 are filled from
`results/metrics/`.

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

## Known limits

- Ensemble membership was chosen on the whole 2022-23 season (stated in Limitations).
- Four models in S5 Table (random forest, Chronos, two Holt-Winters) were not rerun after the corrections.
- `imdc_presentation.tex`, `reports/` and most of `docs/` still show v1 numbers.
