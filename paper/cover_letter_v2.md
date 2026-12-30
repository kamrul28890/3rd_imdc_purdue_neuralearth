# Cover letter (v2)

**Status:** goes with `imdc_paper_v2.tex`, venue-neutral. Fill the slots marked `[[ ]]` once a venue is chosen.

---

Dear [[Editor name / "Editors"]],

We submit **"Full-season probabilistic dengue forecasting in Brazil: season-dependent rankings, metric-dependent winners,
and a recalibration gain produced by leakage"** for consideration as a Research Article in *[[Journal]]*.

Brazil's 2024 dengue epidemic was four times larger than any other year since 2010. Health agencies need forecasts months
ahead of such a season, and it is unsettled which kind of model to trust and how much of a reported improvement survives strict
evaluation. We compared 28 models and variants on the 3rd Infodengue-Mosqlimate Dengue Challenge, over four
seasons and 26 Brazilian states, at 16 to 67 weeks ahead.

The paper reports three main results.

1. **Rankings changed with the season and with the score.** A recurrent network was among the best single models in two
   seasons and the worst of all in the 2024 epidemic, in each of four training runs. The leading model also changed when skill was weighted by
   cases instead of by state.
2. **A recalibration gain of 5 to 6 percent was a leak.** The season used for tuning ended 15 weeks after the next forecast was
   issued. Without those weeks the gain disappeared, and accuracy in the typical state was 7 percent worse. The error was our own, it passed our
   earlier checks, and any forecast issued a season ahead is open to it. We give a date rule that prevents it.
3. **Most tested changes were small beside training variation.** Five of nine changes moved scores by no more than
   retraining the network did.

In the challenge organizers' independent evaluation, our submitted ensemble was one of five models that beat the reference model
stably.

[[One or two sentences on fit with the journal.]]

An earlier version of this work, including the leaked result, is visible in the history of our public repository. The manuscript states and
corrects it. Code, forecasts and scores are available at
https://github.com/kamrul28890/3rd_imdc_purdue_neuralearth. The Supporting Information includes the EPIFORGE 2020 checklist.

The manuscript is original and is not under consideration elsewhere. All authors have read and approved it. [[Confirm before
sending. State here if a related manuscript by the same team is submitted elsewhere.]] The authors declare no competing interests
and received no specific funding. The study used only aggregate public surveillance data and required no ethical approval.

Sincerely,
Md Kamruzzaman Kamrul, on behalf of all authors
Purdue University, West Lafayette, IN, USA
kamrul28890@gmail.com
