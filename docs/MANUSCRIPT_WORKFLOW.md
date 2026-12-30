# Manuscript-to-submission workflow — IMDC 2026 paper (2026-09-12)

> **Superseded results (note of 30 December 2026).** This is a dated working document and its text is left as written.
> The scores in it predate the December 2026 corrections. Its claim that conformal recalibration improved the ensemble (1234 to
> 1162) came from a calibration leak; without the leak the scores are 1232 and 1230. Current results are in the README, and
> `paper/CHANGES_v2.md` lists every finding that changed.

The ordered checklist for turning the current draft into a submission-ready manuscript for PLOS
Computational Biology, executed one step at a time as the user asked. Each step closes specific
items from `docs/MANUSCRIPT_GAP_AUDIT.md` (the diagnosis) using the exact checklist in
`docs/EPIFORGE_COMPLIANCE.md` where relevant. `docs/PAPER_PLAN.md` remains the reference for
overall structure/outline/writing-style rules (§0 there is binding for every edit in every step
below) — this document does not repeat it, only sequences the remaining work.

**Mandatory verification gates after any edit** (the first two are not enough on their own):
1. Two `pdflatex` passes, zero errors, zero `undefined` warnings.
2. `grep -c "—"` returns 0 in both files; no UK spellings (`colour`, `centred`, `labelled`).
3. **Stripped-command scan.** `pdflatex` reports nothing when a backslash is lost, because
   `Section~ef{sec:extended}` is valid literal text, not a broken command. This happened twice on
   2026-09-13: a Python replacement string containing `\ref` had its backslash consumed, turning
   `\r` into a carriage return, and both documents compiled clean while the PDF printed raw
   `ef{...}`. Check the rendered output, not the source: `pdftotext imdc_paper.pdf - | grep -c
   "ef{\|extbf{\|citep{\|emph{"` must be 0. Prefer the Edit tool over scripted string replacement
   for any text containing backslashes.

**How to use this:** work one step at a time; do not skip ahead. Each step ends with a compile +
verification gate (matching this project's own established discipline: run the fast test suite
and both `pdflatex` passes before calling a step done, the same way every code change in this
repo is verified before being called complete). Re-read `MANUSCRIPT_GAP_AUDIT.md` §3 (literature)
close to actual submission — it is a dated snapshot, not a standing fact.

## Step 1 — Density pass on the abstract and Author Summary
- **Reframed 2026-09-12** (see `MANUSCRIPT_GAP_AUDIT.md` §2): venue is undecided, so this is not a
  trim-to-a-limit task. Tighten both for density: cut redundant clauses and throat-clearing,
  shorten sentences, keep every one of the four numbered findings and every number in the
  abstract. In the Author Summary specifically, plain-language every named technical term ("WIS,"
  "conformal recalibration," "normalized WIS") per EPIFORGE item 15's nonspecialist-reader intent,
  since that's a completeness/accessibility improvement independent of length.
- Gate: recompile, zero pdflatex errors. Re-run the word count out of curiosity, not as a
  pass/fail check; report it either way.

## Step 2 — Related-work and positioning
- Verify exact bibliographic details (volume, pages, DOI) for the four sources in
  `MANUSCRIPT_GAP_AUDIT.md` §3 before writing `\bibitem` entries — do not trust search-snippet
  formatting as final.
- Add all four as `\bibitem` entries and `\citep{}` them at the locations specified in §3.
- Write the one-paragraph novelty/positioning addition from `MANUSCRIPT_GAP_AUDIT.md` §4
  (differentiating this paper from Wu et al. 2025's larger multi-country sweep).
- Gate: recompile (two `pdflatex` passes for citation resolution), confirm no `undefined
  citation` warnings, re-run the em-dash/cliché-vocabulary grep from `PAPER_PLAN.md` §0 on the
  new prose.

## Step 3 — EPIFORGE upgrade — **DONE 2026-09-12**
- S5 Text now carries the full 19-item checklist in the guideline's own numbering and wording,
  grouped by its five categories, as a three-column table (#, item, location).
- Locations are given by **section name, not section number**, deliberately: the SI is a separate
  document, so cross-file `\ref` is unavailable, and hardcoded numbers are exactly the fragility
  flagged in `MANUSCRIPT_GAP_AUDIT.md` §7. Section names survive reordering.
- Compliance-claim sentence added, naming the guideline and the item count (19).
- Item 16's provenance-manifest interpretation is now stated explicitly in the S5 Text preamble
  rather than left implicit, and items 18/19's "if applicable" condition is answered explicitly
  (both apply; addressed for the 2024 season).
- Item 18 strengthened in the **main text**: Discussion, Robustness under regime shift now states
  the concrete public-health recommendation (prefer a recalibrated ensemble to the single
  best-scoring model, because the season a leaderboard-topping model fails in is by construction
  the season with no precedent in the training record).
- Also fixed: the SI's opening paragraph listed only S1-S7 while the document contains S8 and S9.
- Verified: two pdflatex passes on both documents, zero errors, all 19 rows present, and a
  baseline compile of the pre-edit SI (`git show HEAD:...`) confirmed the new table introduced
  **zero** new overfull boxes (all four are pre-existing at identical magnitudes).

## Step 4 — Statistical-rigor additions — **DONE 2026-09-12** (both approved and built)
- **Diebold-Mariano justification** added to Methods, Scoring, with `diebold1995` cited: states
  that DM is the more common choice and why a block bootstrap over state-season units fits this
  panel better (DM assumes one long weakly-dependent error series; we have 26 short,
  cross-sectionally correlated state series with one season an order of magnitude harder).
  Preempts the reviewer question without needing to run DM tests.
- **PIT calibration figure** built (`scripts/make_paper_pit_fig.py`, new SI section S9 Text +
  S7 Fig). Two implementation details that a naive version would get wrong, both documented in
  the script docstring and the SI text:
  - The nine quantile levels cut **unequal-width** bins (25 points at the centre, 2.5 at the
    tails), so panels plot observed/expected share, not raw counts, which would make the wide
    central bins look over-full by construction.
  - Counts are discrete and tie against their own quantiles (the all-zero-median sparse case), so
    it uses the **non-randomized PIT for discrete data** (an observation tied against $k$
    quantiles contributes $1/(k+1)$ to each bin it could occupy). A naive assignment would charge
    every tie to the bottom bin and manufacture a spike there.
- The figure earned its place rather than ticking a box: it shows three things the four-level
  reliability curve cannot. The GRU's overconfidence is symmetric (both tails over-full, centre at
  half share); **every** model over-populates the topmost bin, which is the 2024 under-prediction
  restated distributionally; and conformal recalibration cuts that topmost-bin excess from 4.4x to
  2.4x nominal while leaving the rest flat.
- Near-empty lowest bins for the mechanistic model (0.01) and conformal ensemble (0.00) are an
  expected non-negativity artifact (lower quantiles clipped at zero, so a zero observation ties
  rather than falling below), disclosed in the SI text so it does not read as a defect.
- SI sections renumbered: the glossary moved S9 to S10. Verified safe first: the main text makes
  **zero** references to SI section numbers, so all affected references were internal.
- Gate met: fast test suite 113 passed; two pdflatex passes on both documents, zero errors, zero
  undefined citations; the four SI overfull boxes are unchanged pre-existing ones, no new ones.
- **Created two new hardcoded cross-references** (SI S9 Text cites main-text "Fig 8" and "Fig 9B").
  Verified correct against the current figure order at time of writing. Add to the Step 7 recheck.

## Step 5 — Full SI audit — **DONE 2026-09-12**

Completed: all 17 em-dashes fixed (uniform `\textbf{term} —` glossary separator, replaced with a
colon, which reads better than a comma for a glossary); the 83.6pt equation overflow eliminated by
splitting the WIS and interval-score definitions into an `aligned` block; the S2 Table overflow cut
from 44.4pt to 6.9pt (`\footnotesize` plus removing a redundant "(chosen)" label that duplicated
what the caption already says); "Results Section~2.11" re-verified as still correct.

**Two substantive defects the numbers check surfaced, neither of which was on the audit list:**
1. **S2 Table claimed to score "every member subset" but showed 8 of 11.** Recomputing the full
   sweep from `final_scored.csv` reproduced all 8 published rows exactly and revealed three
   missing subsets (Climatological+XGBoost+Mechanistic 1174/0.567/0.416/0.358;
   XGBoost+GRU+Mechanistic 1204/0.581/0.398/0.336; Climatological+XGBoost 1207/0.583/0.389/0.310).
   All three added, so the completeness claim is now true and checkable. None of them changes any
   claim in the surrounding text, which was re-verified against the full 11.
2. **A clause inverted a fact.** The text described XGBoost+GRU as "the worst composition of all on
   the reported ordinary-season metric, 0.365 notwithstanding." Its 0.365 is the *best*
   ordinary-season value in the table; it is the worst on *all-season* normalized WIS (0.601). The
   clause also glided past a real tension with "notwithstanding": that subset beats the deployed
   composition on fold 1 (0.282 vs 0.306), which is the criterion the same paragraph argues should
   govern. Rewritten to state the tension plainly and answer it: the composition was fixed in
   advance by structure (one baseline, one gradient-boosted, one deep model) rather than selected
   from the table, and a 0.024 margin picked out of eleven candidates on a single fold is the
   search artifact this discipline exists to discount. The honest version strengthens the
   paragraph's own argument instead of hedging around it.

Verified: S4 Table reproduced exactly from current results; S2 Table's 8 original rows reproduced
exactly; zero em-dashes; zero errors; remaining overfull boxes are 0.43pt, 6.9pt, and 3.97pt, all
imperceptible and comparable to the main text's 1.76pt.

### Original step definition (kept for reference)
- Read `imdc_paper_SI.tex` end to end (already done once for this workflow's own drafting, but
  re-read after Steps 1-4 land, since they touch it).
- Fix all 17 em-dash instances in S9 Text per `MANUSCRIPT_GAP_AUDIT.md` §6 — rewrite each as
  comma/colon/two-sentence per the project's own style rule, don't just delete the dash.
- Recheck the hardcoded "Results Section~2.11" cross-reference in S9 Text against the *then-current*
  subsection count (a fresh `grep -n "^\\subsection{" paper/imdc_paper.tex` count) — it may have
  shifted if Steps 2-4 added or removed any main-text subsection.
- Verify every number in the SI's tables (S2, S4) is still consistent with the latest
  `results/metrics/*.csv` — this project has already caught real staleness bugs this way twice
  (the September data-refresh resync, and today's presentation resync); treat SI numbers with the
  same suspicion as main-text numbers, not as a lower-stakes appendix.
- **Fix two pre-existing overfull boxes found during Step 3** (measured against a baseline compile
  of the pre-edit file, so these are confirmed pre-existing, not introduced):
  - **83.6pt (~2.9 cm) past the margin at the WIS display equation in S1 Text.** This is the
    largest overflow in either document and sits in the first SI section a reader reaches. The
    equation puts the WIS definition and the interval-score definition on one line; splitting it
    across two lines (or an `aligned`/`split` environment) is the obvious fix.
  - **44.4pt (~1.5 cm) at the S2 Table** (ensemble composition sweep). Likely the long member
    names in column 1; shorten the labels or reduce the font one step.
  - For contrast, the main text's only overfull box is 1.76pt at the ablation table, which is
    imperceptible and needs no action. These two do not meet that bar.
- Gate: recompile the SI, zero em-dashes (`grep -c "—"` returns 0), zero pdflatex errors, and both
  overfull boxes above resolved or consciously accepted with a reason.

## Step 6 — Figures and tables final polish — **MOSTLY DONE 2026-09-12** (one open decision)

Method: rather than eyeball 17 images, the palette audit was done by extracting every hex constant
and colormap from the figure scripts and checking whether the same model wears the same colour
everywhere. That found both defects below mechanically; the images were then reviewed at full size
to confirm.

**Fixed:**
1. **Red-green heatmap (accessibility).** `paper_state_heatmap.png` used `RdYlGn_r`, and the whole
   reading of it is "is this cell better or worse than baseline", with the colourbar and two SI
   passages stating the meaning as *colour alone* ("green = better, red = worse"). Red-green
   diverging is unreadable for the roughly 8% of men with red-green CVD. Switched to `RdBu_r`,
   which keeps red = worse, stays separable under every common CVD type and in greyscale, and is
   in fact more legible here: the near-baseline cells now read as near-white instead of muddy pale
   yellow-green. `vmin/vmax` were already symmetric, so the neutral midpoint correctly sits at
   baseline parity. Both SI passages and the caption updated, and the caption now points to the
   released `log_relative_wis_by_state.csv` as the numbers-not-colours fallback.
2. **Same model, two colours.** `ensemble_conformal` was `#0b0b0b` (ink) in the tier-1 and
   `make_figures.py` figures but `#1b6ca8` (blue) in `paper_conformal.png`. Aligned to ink, with
   `ensemble_vincent` moved to the shared `MUTED` grey. This also separates the two series by
   lightness rather than hue, so that figure now survives greyscale printing and CVD, which the
   previous blue-against-grey pairing did not.

**Checked and found acceptable, no change made:**
- Entity colours are otherwise consistent across `make_figures.py` and `make_paper_tier1_figs.py`
  (climatological blue, XGBoost red, GRU green, mechanistic purple, conformal ink, median grey).
- The near-duplicate hues (`#1b6ca8` / `#2a78d6` / `#1b4f8a`; `#e34948` / `#c0392b`) are used for
  *non-entity* roles (generic estimate markers, timeline elements, WIS-decomposition components),
  so they do not create identity confusion. Not worth churning working figures.
- `paper_stability.png` direct-labels every point in its own colour, so identity is never
  colour-alone there.
- `paper_wis_by_fold.png` carries 8 series on a legend with no direct labels, which puts the
  XGBoost-red and GRU-green pair at CVD risk. Bar order is fixed and matches legend order, so
  position is a genuine secondary encoding. Acceptable, but it is the weakest figure on this axis.

**Open decision, needs the user (not fixed unilaterally because it changes a main-text figure the
Results text describes):** `paper_conformal.png` panel A plots mean WIS per season for the
Vincentization and conformal ensembles on a log axis spanning roughly 300 to 3600. Its stated
message is that "the gain concentrates in the 2024 outlier season at a small cost in ordinary
seasons", but at that scale an 8% change (3574 to 3297) is invisible: all four bar pairs read as
equal height, so the panel does not show what its caption claims. The encoding, not the data, is
the problem. Proposed fix: replace panel A with the per-season *change* (conformal minus
Vincentization, or percent change), which puts the gain and the small ordinary-season cost on an
axis where both are visible, and states the claim directly rather than asking the reader to
compare two near-identical logs.
- Re-open every figure referenced in the main text and SI (not yet done in the audit — see
  `MANUSCRIPT_GAP_AUDIT.md` §9) and check: colorblind-safe palette, consistent styling across all
  ~13+ figures (same font, same color mapping for the same model across figures), captions
  self-contained (a reader should understand a figure without re-reading the Results text).
- Confirm figure file formats meet PLOS's post-acceptance requirements (checked at this step so it
  isn't a scramble later, even though initial submission is format-free per
  `MANUSCRIPT_GAP_AUDIT.md` §1): typically TIFF/EPS/PDF at specified minimum resolution, separate
  files rather than embedded-only.
- Gate: visual review of each figure at full size (not the thumbnail scale of a compiled page);
  no automated gate here, this is a human/visual-judgment step.

## Step 7 — Full numbers-consistency pass — **DONE 2026-09-12**

Every number in the main text and SI was recomputed from the committed `results/metrics/*.csv`
rather than spot-checked. **All of them matched**, which is the expected outcome given the
September resync but is worth having established rather than assumed:

| Group | Checked | Result |
|---|---|---|
| Table 1 leaderboard | 10 models x (WIS, nWIS all, nWIS ex-2024, 4 coverage levels) | exact |
| Table 2 WIS by fold | 9 models x 4 folds | exact |
| LightGBM fold figures cited in text (3332, 665) | 2 | exact |
| Conformal factors | 1.08 / 1.04 / 1.19 / 1.86 | exact |
| Abstract out-of-sample reduction | 6.2% on folds 2-4 | exact |
| Chikungunya Tables 4 and 5 | 6 models x (WIS, 2 coverage) + 6 x 4 folds | exact |
| Chikungunya state nWIS (0.62) and city nWIS (0.60, 0.87), city coverage (39%) | 4 | exact |
| Operational metrics table | ensemble and XGBoost x 4 quantities | exact |
| Horizon-stratified nWIS (0.255, 0.388, 0.338, 0.349) | 4 | exact |
| Fold-2 WIS decomposition (2675 / 621 / 1) | 3 | exact |
| Stability means and standard deviations | 6 | exact |
| Bootstrap CI on conformal nWIS and 5 paired comparisons with CIs | 12 | exact |
| PIT ratios added in step 4 | 6 | exact |

**One imprecision found and fixed:** the stability paragraph called the mechanistic model's 0.04
"the lowest variability of any model." The seasonal-naive baseline is 0.000, lower, but only
because relative WIS is measured against it, so its variability is zero by construction. Reworded
to exclude the baseline explicitly rather than leave a claim that is literally false.

**Cross-reference recheck (from the accumulating list):** "Results Section~2.11", SI "Fig 8" and
"Fig 9B" all re-verified as still correct after this session's edits.

### Original step definition (kept for reference)
- **Cross-reference recheck (accumulating list).** The SI is a separate document, so it cannot
  `\ref` into the main text and every main-text pointer in it is a hardcoded string. Verify each
  against the then-current numbering: SI S10 Text glossary cites "Results Section~2.11"; SI S9
  Text cites "Fig 8" (Calibration and its correction) and "Fig 9B" (WIS decomposition). All three
  were correct when written; they are exactly what goes stale when a section or figure is added.
- Cross-check every number that appears in the abstract, author summary, results tables, and
  in-text citations of specific figures against the current `results/metrics/*.csv` files, treating
  this exactly like the September resync and the presentation resync earlier this session: a
  systematic re-derivation, not a spot check.
- Specifically re-verify the new log-linear-pooling ablation numbers (added 2026-09-12) are still
  current if any upstream model or ensemble composition changes between now and this step.
- Gate: a written list of every number checked and its source file, not just "looks fine" — matches
  this project's own established verification discipline (see `superpowers:verification-before-completion`).

## Step 8 — Prose and style pass — **DONE 2026-09-12**

Mechanical gates, both documents: zero em-dashes; zero `PAPER_PLAN.md` §0 cliche terms (the single
"robustly" hit is substantive, "how robustly" meaning how robust the performance is, not the filler
use the rule targets); zero doubled words; zero double-spaced sentence breaks; genuine filler words
total seven across 25 pages (`actually` x4, `very` x2, `simply` x1).

**Defects found and fixed:**
1. **Spelling inconsistency I introduced myself.** The paper uses US spelling (`centered`,
   `modeling`), and my step 4 and step 6 additions brought in `colour`, `centre`, `centred` x2,
   `labelled`, and `greyscale`. All normalized to US, plus one pre-existing `(grey)` in a main-text
   caption. Worth noting as a process lesson: new prose should inherit the document's existing
   conventions, and a spelling-variant grep is the cheap way to catch it.
2. **A garbled parenthetical in the SI**, pre-existing: "was not adopted (main text the main text,
   negative results)", evidently a botched edit. Now "(see the negative results in the main text)".
3. **Repetition clusters.** `rather than` appeared 33 times, with three inside five lines in Methods
   and three inside ten lines in Results. Varied to `not`, `instead of`, and `instead` at the
   tightest points; now 30, with no cluster tighter than six lines. The construction is legitimate,
   so the goal was breaking up the clusters, not eliminating it.

**Reviewed and left as-is:** the Methods subsections (pipeline overview, data and targets, backtest
design, scoring, models, conformal recalibration, reproducibility) and all back matter read cleanly;
8 sentences begin with "This", all with clear referents; the only multi-comma "run-on" hit is the
enumeration of the nine quantile levels.

**One statement that is not yet true:** the Author contributions section ends "All authors read and
approved the final manuscript." That is standard boilerplate and must be true at submission, but
Easha and Helal have not yet reviewed the current draft. Step 10 exists to make it true; do not
submit until it is.

### Original step definition (kept for reference)
- Full read-through for grammar, flow, and the `PAPER_PLAN.md` §0 style rules (no em dashes, no
  AI-cliche vocabulary, declarative and quantitative sentences, active voice, past/present tense
  discipline).
- Re-run the em-dash and cliché-vocabulary greps on the *entire* paper directory (main + SI) as a
  final gate, not just the sections touched in earlier steps.
- Gate: both greps return 0 hits across `paper/*.tex`.

## Step 9 — Cover letter — **DRAFTED 2026-09-12** (`paper/cover_letter.md`)

Written venue-neutral, since the venue is deliberately still open. It leads with the four
generalizable findings rather than a description of the study, states the breadth-for-depth
trade against recent multi-country evaluations, and carries the standard originality, competing
interests, funding, ethics, and data-availability declarations. Every number in it was taken from
the step 7 verification, not retyped from memory.

Three slots marked `[[ ]]` need the venue decision before it can be sent:
1. Editor name and journal name.
2. The fit paragraph. The draft notes which emphasis suits which kind of venue: a
   computational-methods journal wants the leakage-audited harness, test suite, and
   reproducibility; an epidemiology or global-health journal wants the Ministry-of-Health
   decision-support framing and the operational onset, peak, and burden metrics.
3. Suggested reviewers, if the submission system asks. Left as an author decision, with the note
   that candidates should be independent of the challenge organizers, who are cited throughout as
   the source of both the data and the predecessor sprint.

## Step 9b — Original step definition (kept for reference)
- Draft a cover letter for PLOS Computational Biology highlighting the five-point contribution
  list already in the Introduction, why PLOS Comp Biol specifically (methods rigor +
  reproducibility fit, per `PAPER_PLAN.md` §2's own reasoning), and suggested/excluded reviewers if
  the venue's submission system asks for them (a decision for the user, not something to invent).

## Step 10 — Co-author review (human step, not mine)
- Circulate the near-final draft to Easha and Helal for review and sign-off (ICMJE authorship
  criteria: substantial contribution, drafting/revising, final approval, accountability). Schedule
  this explicitly rather than treating it as implicit — it has not happened yet as of this
  document's writing.

## Step 11 — Submission packaging
- **Figure resolution — DONE 2026-09-12.** All seven figure scripts were writing at 150, 160, or
  200 dpi, below every candidate venue's floor. Raised to 300 across the board (a safe floor
  everywhere: PLOS asks 300-600, and 300 is the common minimum elsewhere) and regenerated all 12
  `paper_*.png` figures plus the EDA set. Layout is unaffected by construction, since matplotlib
  figure size is specified in inches and dpi only changes pixel density; confirmed by both
  documents compiling to the same 25 and 11 pages. PDFs are now 2.0 MB and 0.8 MB, well inside
  submission limits. If the chosen venue wants vector figures (EPS/PDF) rather than raster, that is
  a separate change: swap the `savefig` extension, since every figure is matplotlib-native and
  nothing depends on the raster format.
- Prepare the post-acceptance formatting package early (figures as separate files, SI as a
  separate PDF, cover letter, any reviewer suggestions) even though PLOS's initial submission is
  format-free, so this isn't a scramble after a provisional accept.
- Decide with the user whether to post a preprint (medRxiv/bioRxiv) before or alongside submission
  — consistent with this exact community's norms (`araujo2026` itself was first posted to
  medRxiv); not required, a decision only the user can make.

## Step 12 — Anticipated reviewer questions (optional prep, do close to submission)
- Draft short, honest answers to the questions this audit itself surfaces a reviewer is likely to
  ask: novelty versus Wu et al. 2025's broader multi-country sweep (answered by Step 2's
  positioning paragraph, but worth having a fuller answer ready for a review response); the
  single-team scope; fold-4's partial resolution and what happens if the true 2026-27 forecast
  score, once resolved, contradicts a headline finding.

---

**Explicitly deferred, not forgotten** (from `MANUSCRIPT_GAP_AUDIT.md` §9): a
similarity/plagiarism check and a reference-by-reference DOI audit of the ~35 pre-existing
citations are real remaining gaps this workflow does not yet have a dedicated step for — add one
before Step 11 if time allows, or explicitly accept the risk and note why.
