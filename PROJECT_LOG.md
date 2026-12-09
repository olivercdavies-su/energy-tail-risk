# Project log

What was decided, why, and what comes next, so any session can pick up from here. Newest session at the top. The phased plan (approved 2026-10-24) is at the bottom.

---

## Session 8 (2026-11-30 to 2026-12-09): Phase 7, the freeze and the holdout. Done.

### The freeze (development data only: `scripts/p7_freeze.py`, `results/p7_frozen.json`)
Rule 4.2 with Amendment A1 was applied once over every candidate on the 2015–18 validation window. Each candidate was built by the phase that introduced it, with that phase's own code. Data after 2018 was dropped first.

| Group | Candidates | In the 10% confidence set | Pass the screen | **Frozen** | Runner-up |
|---|---|---|---|---|---|
| Markets, 1 day | 68: 63 scale × shape, 2 baselines, 3 learned | 48 | 40 | **`gjr_1\|t_pool`**: GJR-GARCH-t volatility, pooled Student-t (complexity 4) | `gjr_1\|t_mkt` |
| Markets, 10 days | 132: 130 + 2 learned | 86 | 64 | **`har_sqrt10\|t_mkt`**: HAR volatility × √10, per-market t (4) | `har_sqrt10\|t_pool` |
| Books P1–P5, 1 day | 54 (9 duplicates) | 37 | 20 | **`ewma_1\|t_mkt`**: EWMA on the book, per-book t (2) | `ewma_1\|t_pool` |
| Books P1–P5, 10 days | 108 (19 duplicates) | 69 | 43 | **`ewma_sqrt10\|normal`**: B3 itself, calibrated EWMA-normal × √10 (1) | `ewma_sqrt10\|t_mkt` |

1. **All four choices are the provisional ones from Phases 3–5. Adding the learned models changed nothing.**
   - **At 1 day,** the three learned candidates have the best validation scores: the overlay version is 0.037 better than B3, against 0.025 for GJR-t. All three are in the confidence set. Each fails one or two pooled calibration tests, on the short side as in Phase 6, so the screen excludes them. In 2012–14 all three are worse than B3 (−0.046 to −0.050).
   - **At 10 days** they pass the screen but score worse than HAR (0.012 better than B3, against 0.043) and are more complex (7–8 against 4).
2. **The books reproduce Phase 5 exactly**, as they must: their candidate set did not change.
3. **The runner-up is the rule applied again without its first choice,** on the same confidence set. In every group it is the same volatility model with the other t variant (pooled or per market), or B3 plus a t tail for 10-day books. The section 7 robustness check on the runner-up therefore asks a narrow question: does the tail-pooling choice matter? It is the honest answer to "the second choice under rule 4.2".
4. **Recorded with the freeze:**
   - the overlay entered (rule 4.3 passed again, with Phase 6's numbers);
   - the early-warning specification;
   - the seed;
   - the code commit.
5. **A slip of mine, fixed by re-running.** The first full run recorded "uncommitted code changes: true".
   - I had run the mutation check alongside it. The freeze had already loaded the committed code, but its final `git status` caught a mutation in place.
   - It was re-run on a clean tree (22 minutes) and gave identical tables, which also confirms that the freeze is deterministic.

### The holdout script, committed unrun (`scripts/p7_holdout.py`)
- **What it reports:** everything registered in PROTOCOL sections 5 and 7.
  - **Q1:** the six pooled tests with Holm and the verdict, plus every supporting test per market-side and the desk-usable flag.
  - **Q2:** Diebold–Mariano against B1–B3 with Holm, FZ0 at 1%, tick loss at 99%, per-market-side Diebold–Mariano, and the model confidence set over all 68 one-day candidates on the test window.
  - **Q3:** the 10-day engine.
  - **Q4:** books P1–P5 and the 50 random books.
  - **Q5:** the early warning.
  - **Section 7:** sub-periods; without TTF and NBP; a rolling 5-year estimation window; a 2-day roll for TTF and NBP; implied vol unfiltered (only if an engine uses it, and neither does); levels 1% and 5%; the four runner-ups.
- **Guards:**
  - It refuses to run twice (PROTOCOL section 8).
  - It refuses to run with uncommitted code or a smoke freeze.
  - It records the commit it ran on.
- **Details the protocol leaves open, fixed now** (also in the script's docstring):
  - "Worse" means a two-sided Diebold–Mariano p below 0.05 after Holm over the three baselines, with the engine's FZ0 higher.
  - Supporting tests that cannot be computed (e.g. McNeil–Frey with fewer than 3 breaches) are left out of their Holm family.
  - A random book fails if exact Kupiec 99% gives p < 0.05. The range expected under a correct model is the central 95% of Binomial(50, 0.05), which is 0–6.
  - The base rate for Q5's "baseline vs base rate" comes from events that ended before the test window.
  - The rolling window gives each forecast year's models (baselines included) only the five calendar years before it.
- **How it was checked:**
  - **Unit tests (4) for the verdict logic:** Holm families, the better/worse rule, and the desk-usable flag. Three mutations, all caught (49 in total).
  - **A rehearsal on development data.** The same code runs with data to 2018 and 2015–18 standing in for the test window. It must reproduce the freeze's validation scores, and it does, exactly, for all four frozen engines (e.g. −2.90233 for `gjr_1|t_pool`). It also reproduces:
    - Phase 5's random books (1 and 3 of 50 fail Kupiec 99%);
    - Phase 6's early-warning skill (0.0383, 95% interval [0.006, 0.067]);
    - the learned models' scores.
    
    So the holdout builds the same forecasts the selection judged. It ran in 8 minutes, so the real run (eight years) should take about 20.
  - **A first rehearsal against the smoke freeze** exercised every path, including a baseline chosen as the engine.
  - **The rehearsal's verdicts mean nothing about 2019+.** On 2015–18 the engine "beats" every baseline, but those are the years it was chosen on.

### The run (2026-12-09, on Oliver's go-ahead)
- **How it ran:**
  - `python scripts/p7_holdout.py`, once, on commit `baecd61` with a clean tree. It took 22 minutes.
  - The test window is 2,013 trading days, from January 2019 to 13 October 2026, the workbook's last day.
  - There was no bug and no re-run.
- **One warning, checked: harmless.** Every data load that includes April 2020 prints "invalid value encountered in log".
  - On 2020-04-20 the WTI front month settled at −37.63, so the curve-slope input log(M2/M1) is undefined that day. The code carries the previous day's slope forward, as designed.
  - That input feeds only the early warning and the learned candidates.
  - The engines' WTI returns use the rolled (June) contract and have no gaps. The −0.20 and −0.57 log returns of 20–21 April are in the data.
- **Semi-blind** (PROTOCOL section 9): these years were studied in the earlier project, and general lessons from them shaped this design. A truly blind test would probably look somewhat worse, by an amount nobody can know.

### Results: the registered verdicts (`results/p7_verdicts.json`)
| Question | Verdict | Key numbers |
|---|---|---|
| **Q1** (primary): is the 1-day engine calibrated? | **Calibrated at 1 day** | No Holm-adjusted p below 0.05; the lowest is 0.066 (long side) |
| **Q2** (primary): is it better than the baselines? | **Better than B1, B2 and B3** | FZ0 gain 0.272 / 0.023 / 0.013; Holm p < 0.001 / 0.008 / 0.035 |
| **Q3**: the 10-day engine | **Calibrated.** Better than B1; **not detectably better** than B2 or B3 | Gain 0.336 / 0.035 / 0.009 |
| **Q4**: books, 1 day | **Calibrated.** Better than B1, B2 and B3 | 2 of 50 random books fail Kupiec 99% (0–6 expected) |
| **Q4**: books, 10 days | **Not calibrated** (long 99% VaR and ES). Better than B1; not detectably better than B2. B3 is the engine itself | **10 of 50** random books fail (0–6 expected) |
| **Q5**: stress early warning | **Skill confirmed** at 1.5× | Brier skill 0.039, 95% CI [0.010, 0.065]. At 2×: 0.012 [−0.011, 0.029] |

### Q1: calibration at 1 day (`p7_q1.csv`, `p7_q1_supporting.csv`)
The "ES measure" is the pooled Du–Escanciano statistic over its expected value. A value of 1 means tail losses beyond the 97.5% VaR are as frequent and as deep as forecast; 1.25 means 25% heavier.

| Side | 99% VaR breaches (target 1%) | 97.5% breaches (2.5%) | ES measure (1 = as forecast) |
|---|---|---|---|
| Long | 1.23% (p 0.066; Holm 0.26) | 2.98% (p 0.011; Holm 0.066) | 1.25 (p 0.012; Holm 0.066) |
| Short | 0.97% (p 0.81) | 2.29% (p 0.25) | 0.97 (p 0.59) |

1. **It passes, but the long side is close.**
   - Long positions breach a little more often than forecast, and lose more beyond the 97.5% VaR.
   - Two of the six tests have unadjusted p near 0.01; Holm over the family of six lifts them to 0.066.
   - The short side is on target.
2. **The long-side shortfall is mostly 2019–20.**
   - In that sub-period the long ES test fails (measure 1.44, Holm p 0.033).
   - 2021–23 passes (1.39) and 2024–26 is on target (0.94).
   - COVID and the negative WTI price were crashes, which is where long positions lose.
3. **Per market-side** (12 series; Holm across the 12 within each test):
   - No Kupiec or Christoffersen test rejects.
   - No 250-day window is in the Basel red zone. Brent long has the most yellow windows, 41%.
   - **The rejections:**
     - WTI long fails all three ES tests (Acerbi–Székely, Du–Escanciano, McNeil–Frey). The April 2020 crash is the likely cause, but I have not checked it separately.
     - Brent long fails McNeil–Frey.
     - The dynamic quantile test rejects for Brent short and WTI short: those breaches are partly predictable from past breaches or the weekday.
4. **Desk-usable: 11 of 12 market-sides.** WTI long fails on Acerbi–Székely.
5. **The runner-up gives the same picture,** with a per-market t in place of the pooled one. Its lowest Holm p is 0.051, and it too is desk-usable on 11 of 12. Pooling the tail made no material difference.

### Q2: ranking at 1 day (`p7_q2.csv`, `p7_q2_per_market.csv`, `p7_q2_mcs.csv`)
| Baseline | FZ0 gain, α = 2.5% | One-sided p, Holm | Gain at α = 1% (Holm p) | Tick loss at 99%, t |
|---|---|---|---|---|
| B1 historical simulation | 0.272 | < 0.001 | 0.398 (< 0.001) | 6.1 |
| B2 RiskMetrics | 0.023 | 0.008 | 0.081 (< 0.001) | 2.1 |
| B3 calibrated EWMA-normal | 0.013 | 0.035 | 0.042 (0.004) | 1.4 |

1. **Better than all three, as registered.**
   - Against B3 the gain (0.013) is just above the smallest difference this window could detect between similar models (0.010, PROTOCOL section 6).
   - It is larger at α = 1% and about the same at 5% (0.010, p 0.033). The engine's advantage is deepest in the far tail, which is where Student-t tails differ most from normal ones.
2. **The gain over B3 is concentrated.**
   - **By market-side:** positive in 8 of 12, and individually significant only for TTF (both sides). It is negative, though not significantly, for HH long and for the short side of Brent, WTI and EUA.
   - **By sub-period:** 0.026 in 2019–20 (better), 0.018 in 2021–23 (not detectable), and −0.002 in 2024–26.
   - **Without TTF and NBP** it is 0.005 (not detectable). **With a rolling 5-year estimation window** it is 0.002.
   - So "better than calibrated EWMA" holds for the registered set-up over the whole window, but it rests on European gas and the turbulent years. In the calm 2024–26 period, GJR-GARCH with Student-t tails is no better than EWMA with normal tails.
3. **The engine is not in the test window's 10% model confidence set** (descriptive).
   - The set holds 11 of the 68 one-day candidates, and the engine ranks 42nd.
   - Best are the three learned candidates: a gain over B3 of 0.057, about four times the engine's.
   - Next are the nine implied-vol scale models (0.034–0.043), then the combinations that include implied vol (0.028–0.040).
4. **What point 3 does and does not say.**
   - **The learned models** were excluded on 2015–18 because they failed short-side calibration. Keeping such models out is the screen's job. The registered output does not include their calibration on 2019–26, so whether they would have passed is not known.
   - **The implied-vol models with fat tails** were in the 2015–18 confidence set and passed the screen. `iv_1|t_pool` scored about the same as the engine there (gain over B3 0.026 against 0.025).
     - In 2012–14 it was already clearly better (+0.036 against −0.022).
     - The rule decides on 2015–18 only and breaks ties by complexity, and implied vol cost one point (5 against 4). So the rule took GJR.
     - On 2019–26 that tie-break cost 0.026 in FZ0, which is larger than the engine's whole gain over B3.
   - This is a lesson for a next version, learned after seeing the test. It cannot change this one (PROTOCOL section 8).

### Q3: the 10-day engine (`p7_q3.csv`, `p7_q3_supporting.csv`)
- **Calibrated,** on about 200 non-overlapping 10-day windows per market-side.
  - **Long:** 99% breached in 1.49% of windows; 97.5% in 3.80% (p 0.035); ES measure 1.59 (p 0.024).
  - **Short:** 1.65%, 3.30% and 1.47.
  - Holm lifts the smallest p to 0.14.
  - Every point estimate errs the same way (too many breaches, deeper losses), yet the verdict is a pass. These tests detect scale errors but hardly tail shape at 10 days (section 6). The pass is weak evidence.
- **Ranking:**
  - better than B1 (gain 0.336, Holm p < 0.001);
  - not detectably better than RiskMetrics (0.035, p 0.13) or calibrated EWMA (0.009, p 0.28).
  
  The detectable difference at 10 days is about 0.026.
- **2019–20 is not calibrated.** Long 97.5% VaR was breached in 8.0% of windows, and the ES measure is 3.3. The COVID crash came faster than any 10-day forecast made before it.
- **Per market-side Kupiec** (descriptive only; power 13–23%):
  - 99% breach rates range from 0% to 2.5%;
  - NBP long breaches its 97.5% VaR in 5.9% of windows (unadjusted p 0.011).

### Q4: books (`p7_q4.csv`, `p7_q4_books.csv`, `p7_q4_random.csv`)
- **1 day (EWMA on each book with a per-book t): calibrated.**
  - Pooled: 1.05% at 99%, 2.60% at 97.5%, ES measure 1.10.
  - Better than all three baselines (B3 by 0.013, Holm p 0.004). Against B3 by book:
    - positive for P1–P4, and individually significant for P2–P4;
    - −0.004 for P5.
  - **Desk-usable: 4 of 5.** P1, the long basket, fails Christoffersen: its breaches cluster.
  - **Random books:** 2 of 50 fail Kupiec 99%, inside the 0–6 expected.
- **10 days (B3: calibrated EWMA × √10 with normal tails): not calibrated.**
  - 99% VaR is breached in 1.88% of windows (Holm p 0.026), and the ES measure is 1.58 (Holm 0.026).
  - P2, the short basket, breaches in 9 of 202 windows (4.5%). That is every market rising together, as in 2021–22.
  - **10 of 50 random books fail Kupiec 99%,** against the 0–6 expected; their mean breach rate is 1.84%. With each 10-day Kupiec test alone rejecting only 0.5% of the time under a correct model (section 6), ten failures cannot be chance.
  - **The runner-up is calibrated:** the same volatility with a per-book t tail. It scores 1.19%, 2.97% and an ES measure of 1.25, and is 0.012 better than B3 (not significant). **The normal tail is what fails.**
  - **Why the rule kept normal tails:**
    - At 10 days nothing beat B3 on 2015–18, and the rule prefers the simplest eligible configuration.
    - Four years of non-overlapping windows gave the 10-day tests little power against thin tails (12–15% for the pooled 99% and ES tests, section 6).
    - Eight years with the 2020 and 2022 shocks have enough power.

### Q5: the stress early warning (`p7_q5.csv`, `p7_q5_reliability.csv`)
| Event (21 days ahead) | Event rate | Brier: baseline → full | Skill of full over baseline [95% CI] | Baseline over the base rate |
|---|---|---|---|---|
| vol ≥ 1.5× | 9.1% | 0.0825 → 0.0792 | **0.039 [0.010, 0.065]** | 0.006 |
| vol ≥ 2× | 3.7% | 0.0363 → 0.0358 | 0.012 [−0.011, 0.029] | 0.007 |

1. **It replicates.** The skill is 0.039 against 0.038 in development, and the interval excludes zero. Like development, it is small.
2. **The full model is well calibrated.**
   - Every decile's forecast is within 1.6 points of what happened.
   - The riskiest decile forecasts 23.3% and sees 24.2%; the safest forecasts 1.4% and sees 2.4%.
   - The baseline (vol state alone) spreads only from 5% to 13% and barely beats the base rate.
3. **At 2× the skill is not significant,** as in development.

### Section 7: robustness (descriptive; `p7_robustness.csv`)
Gains are in FZ0 over B3; "n.d." means not detectably different.

| Check | 1-day markets | 10-day markets |
|---|---|---|
| 2019–20 (COVID, negative WTI) | **Not calibrated** (long ES). Better than B1–B3 (+0.026) | **Not calibrated** (long 97.5% and ES). n.d. from all three |
| 2021–23 (gas crisis) | Calibrated. Better than B1 and B2; n.d. from B3 (+0.018) | Calibrated. Better than B1 only (−0.008) |
| 2024–26 | Calibrated. Better than B1 only (B3: −0.002) | Calibrated. Better than B1 only (+0.010) |
| Without TTF and NBP | Calibrated. Better than B1 only (B3: +0.005) | Calibrated. Better than B1 only (+0.028) |
| Rolling 5-year window | Calibrated. Better than B1 only (B3: +0.002) | Calibrated. Better than B1 only (−0.014) |
| 2-day roll for TTF and NBP | Unchanged (+0.013) | Unchanged (+0.011) |
| α = 1% | Better than all three (+0.042) | Better than B1 and B2; n.d. from B3 (+0.071, p 0.063) |
| α = 5% | Better than all three (+0.010) | Better than B1 only (+0.002) |
| Runner-up (other t variant) | Same within 0.0005 | Same within 0.003 |
| Implied vol unfiltered | Not applicable: neither engine uses implied vol | |

For books, the 1-day runner-up (pooled t) matches the engine. The 10-day runner-up (per-book t) is calibrated where the engine is not (Q4).

In 2024–26, 10-day short positions breach 99% VaR in 2.3% of windows (ES measure 2.2), yet the test passes. That period has about 70 windows per series, so a pass there means little.

### What it means: the answer to the project's question
1. **At 1 day, for single markets: yes, with caveats.**
   - The frozen engine passed the registered calibration test on eight years that include COVID, negative oil and the European gas crisis.
   - 11 of 12 market-sides are desk-usable, and no 250-day window is in the red zone.
   - It beat historical simulation and RiskMetrics clearly, and calibrated EWMA narrowly.
   - **The caveats:**
     - Long positions in a crash are its weak point: 2019–20, and WTI long throughout.
     - Its edge over calibrated EWMA comes from European gas and the turbulent years.
2. **At 10 days the engine is calibrated but no better than calibrated EWMA × √10.** For books, normal tails at 10 days are not enough. A desk using this should put a fat tail on its 10-day book VaR, as the runner-up did.
3. **The early warning works, modestly,** and its probabilities can be taken at face value.
4. **Lessons for a next version** (learned after seeing the test; nothing here is acted on):
   - Breaking ties by complexity chose GJR over implied vol, against 2012–14's evidence. That cost more than the engine's whole gain over B3.
   - Requiring fat tails at 10 days, instead of letting the simplest model win, would have avoided the book failure.
   - The best forecasts in the test window came from the learned models. Whether their short-side miscalibration persisted is the open question.

### Things I'm unsure about
- **How much the semi-blind design flattered the results.** The design used general lessons from these years (scale-free modelling; the gas regime). A blind test needs data after 2026-10-13.
- **Breadth.** Two shocks dominate the window, and TTF–NBP and Brent–WTI move almost together. The gain over B3 rests on few independent episodes.
- **The Q1 pass is narrow on the long side** (Holm p 0.066 twice). A different but equally reasonable registered test family could have tipped it.

### Next
Nothing registered remains. Possible follow-ups, each Oliver's call:
- **a forward test** on a new data pull after 2026-10-13, the first truly blind one;
- **a clearly labelled exploratory look** at the learned and implied-vol candidates on 2019–26 (calibration as well as score), as input to a next version.

---

## Session 7 (2026-11-24): Phase 6, learned model and stress early warning. Done.

### Design, fixed and committed before anything is fitted
1. **Inputs (scale-free, known at the origin, the same for every model below):**
   - **vol state:** log of EWMA vol over its trailing 1-year average (calm-before-storm, mean reversion);
   - **trend move:** the last 5 days' return in the direction of the 12-month trend, in EWMA-vol units (the previous project: trend moves precede vol rises);
   - **last shock:** the last day's return over the previous day's EWMA vol, signed (tail asymmetry reacts to direction);
   - **shock size:** the absolute 5-day return in EWMA-vol units;
   - **implied/realised:** log(implied vol / EWMA vol) for HH, Brent and WTI after the plausibility filter, and 0 elsewhere, with an availability flag;
   - **curve slope:** log(M2 / M1) at the origin (contango or backwardation);
   - **Monday:** 1 if the target day is a Monday (the weekend effect in European gas).
2. **Learned linear model (PROTOCOL: "a linear model of VaR and ES multiples fitted by minimising FZ0"):**
   - It starts from each horizon's provisional choice: `gjr_1|t_pool` at 1 day, `har_sqrt10|t_mkt` at 10 days.
   - It multiplies that configuration's volatility by m = exp(x′β), keeping its shape. VaR and ES therefore scale together, and the model still gives a full distribution (PIT, draws) for every test.
   - β is fitted per side (long, short), pooled over the six markets, by minimising the mean FZ0 at α = 2.5% over training origins whose target ended by the cut-off.
   - Annual expanding refits. Inputs are standardised with the training mean and sd. Nothing is tuned.
3. **Early warning (PROTOCOL Q5, rule 4.3):**
   - **Events:** next-21-day realised vol ≥ 1.5× (main) and 2× the calibrated EWMA vol at the origin.
   - **Models:** a baseline logistic on the vol state alone, and a full logistic on all the inputs. Both pooled across markets, refitted annually on windows that ended by the cut-off.
   - **Evaluation on 2015–18:** Brier score; Brier skill against the baseline with 90% (rule 4.3) and 95% (Q5) intervals from a 21-day block bootstrap over dates; reliability by decile.
4. **The overlay enters only if rule 4.3 passes at 1.5×.** If it does, the full model's predicted probability becomes one more input to the learned linear model (a "learned + overlay" candidate).
5. **The neural network is built only if the linear model helps:** its pooled validation FZ0 is below its starting configuration's, with one-sided Diebold–Mariano p < 0.10, at 1 day or at 10 days.
6. **Complexity (PROTOCOL 4.1):** learned scale 6 plus the shape (t: 1), so 7; the overlay adds 1. A network counts as "learned" (6), as the protocol ranks it.

### Done (linear model and early warning)
- **`etr/learned.py`:**
  - the inputs;
  - the FZ0-fitted multiplier;
  - stress events, the pooled logistic models, Brier skill with block-bootstrap intervals, and reliability;
  - the walk-forward assembly (annual refits, training targets purged at the cut-off).
- **134 tests (9 new).** They check that:
  - the multiplier recovers a known effect on both sides and ignores an irrelevant input;
  - inputs, fits and forecasts have no look-ahead;
  - a year's fit ignores that year's returns;
  - stress events look exactly 21 days ahead;
  - Brier skill sees information and not noise;
  - the forecast applies the multiplier it was fitted with.
- **Mutation check: 40 bugs, all caught.** Five are new:
  - training targets run past the cut;
  - FZ0 objective missing 1/α;
  - inputs peek a day ahead;
  - events include the origin day;
  - the multiplier applied to variance rather than volatility.
- **`scripts/p6_learned.py`:** runs the design above on development data. Data after 2018 is dropped first, and decisions use 2015–18.

### Results: early warning (`results/p6_early_warning.csv`, `results/p6_reliability.png`)
| Event (21 days ahead) | Window | Event rate | Brier: baseline → full | Skill of full over baseline [90% CI] |
|---|---|---|---|---|
| vol ≥ 1.5× | **2015–18** | 7.9% | 0.0728 → 0.0700 | **0.038 [0.012, 0.062]** (95%: [0.006, 0.067]) |
| vol ≥ 1.5× | 2012–14 | 8.6% | 0.0799 → 0.0789 | 0.013 [−0.011, 0.036] |
| vol ≥ 2× | 2015–18 | 2.1% | 0.0211 → 0.0210 | 0.004 [−0.026, 0.026] |
| vol ≥ 2× | 2012–14 | 2.4% | 0.0243 → 0.0231 | 0.049 [0.022, 0.110] |

1. **Rule 4.3 passes at 1.5×**, so the overlay is a candidate. Q5's 95% interval also excludes zero.
2. **The skill is small.** A Brier skill of 0.04 means the full model removes 4% of the baseline's squared error. In 2012–14 it is positive but not significant.
3. **Where it helps is ranking.** The full model spreads its forecasts from 3% to 19%, and the top decile sees the event 22% of the time. The baseline, the vol state alone, is squeezed into 7–11% and its deciles are not even in order. On its own the vol state barely beats the base rate (skill 0.004 in 2015–18, −0.05 in 2012–14). Calibrated EWMA already absorbs most of what the vol state knows, because the event is defined against it.
4. **At 2× the events are too rare to judge:** 2% of days, about 20 independent episodes per window. The two windows disagree, and the full model's top decile forecasts 8% against 4% observed.

### Results: learned linear model (`results/p6_learned.csv`, `results/p6_learned_params.csv`)
Pooled FZ0 gain (positive = better) and one-sided Diebold–Mariano p. The 2012–14 gain is in brackets. "Fails" counts the six pooled calibration tests at 5%.

| | vs starting config | vs B3 | Fails |
|---|---|---|---|
| 1 day: `gjr_1\|t_pool` (start) | | 0.025 (p 0.003) [−0.022] | 0 |
| 1 day: **learned** `learn_1\|t_pool` | **0.012 (p 0.084)** [−0.026] | 0.036 [−0.048] | **2** |
| 1 day: learned + overlay | 0.013 (p 0.070) [−0.024] | 0.037 [−0.046] | 1 |
| 10 days: `har_sqrt10\|t_mkt` (start) | | 0.043 (p 0.007) [−0.054] | 0 |
| 10 days: learned | −0.031 (p 0.83) [−0.080] | 0.012 [−0.134] | 0 |
| 10 days: learned + overlay | −0.031 (p 0.82) [−0.098] | 0.012 [−0.152] | 0 |

1. **At 1 day the linear model clears the bar set for building a network** (p 0.084 < 0.10). But that is all it does:
   - the gain reverses in 2012–14;
   - it fails two pooled tests on the short side: 97.5% breaches 3.09% (p 0.027) and the ES ratio is 1.21 (p 0.047).
   
   Its starting configuration passed all six. The selection rule's screen would reject it as it stands.
2. **Why it breaks calibration: the short-side constant.** Every year the fit shrinks short-side volatility by 3–5% (constant −0.03 to −0.05). In training, GJR-t pooled was slightly too wide for short positions. In 2015–18 it was not, so the shrunk forecasts under-cover. FZ0 improves on average because the inputs do sort days, while the level is off.
3. **What the inputs say (1 day; the signs are stable across all seven refits):**
   - implied above realised vol widens both sides (+0.06 to +0.10 per sd), the clearest effect;
   - a large 5-day move widens them (+0.02 to +0.06);
   - Monday targets widen the short side (+0.06 to +0.09): the weekend gap in European gas;
   - an up-move yesterday widens the short side (+0.02 to +0.07): squeezes cluster.
   
   These match what Phase 2 found about implied vol and weekdays, now in tail units.
4. **At 10 days the learned model is worse than its start.** With overlapping 10-day targets there are about a tenth as many independent observations as at 1 day, and nine inputs overfit them. The overlay adds nothing at either horizon. Its probability is a function of the same inputs, so the multiplier can already learn it; its coefficient changes sign between years.
5. **By the committed rule the network is built, at 1 day.** The design comes next, committed before any training.

### Network design, fixed and committed before any training
1. **Where: at 1 day only, on `gjr_1|t_pool`.** That is the horizon where the linear model met the rule.
   - At 10 days the linear model already lost to its starting configuration.
   - A more flexible model on about a tenth as many independent observations can only overfit more.
   - Building it there anyway would add a comparison we already expect it to lose.
2. **What it is:** the same volatility multiplier, with a nonlinear correction added to the linear one:
   - log m = b₀ + x′β + Σⱼ vⱼ tanh(wⱼ′x + cⱼ), for j = 1…8;
   - the correction is one hidden layer of 8 tanh units;
   - it uses the same 8 inputs, standardised and clipped as before, with log m limited to ±3;
   - it is fitted per side and pooled over markets, on the same t shapes.
   
   There is no overlay input: the overlay is a function of the same inputs, so a network can learn it.
   - **Why tanh:** it is smooth and bounded, so the correction can never exceed Σ|vⱼ|, however extreme an input. A ReLU network extrapolates in straight lines into inputs it has rarely seen, which is exactly where a risk forecast matters.
   - **Why 8 units (89 parameters):** about 10,000 training rows per side at the last refit, but only about 250 of them are 2.5% breaches, and those carry most of the information in FZ0. The network is small on purpose.
3. **It starts as the linear model.**
   - The linear part starts at the linear model's fitted β (same training data) and the output weights v at 0. Before training, the network *is* the learned linear model.
   - The hidden weights start random, w ~ N(0, 1/8), with c = 0.
   - So training asks only one question: does a nonlinear correction help?
4. **Training.**
   - The loss is the same mean FZ0 (α = 2.5%), plus weight decay 10⁻⁴ × (Σw² + Σv²) on the network weights, but not on the linear part.
   - The optimiser is full-batch Adam with learning rate 0.01.
   - Gradients are analytic: backpropagation through FZ0. A test checks them against finite differences.
5. **When to stop (early stopping):**
   - Split the training origins by date. The latest 25% form an inner validation set. The earlier origins whose targets ended before the split are inner training.
   - Refit the linear model on inner training, then train the network from it for up to 1,000 steps, checking inner-validation FZ0 after each one. Stop after 100 steps without improvement.
   - Keep the step count k* with the lowest inner-validation FZ0. k* = 0, which means the linear model, is allowed.
   - Then refit on all training origins: start from the full-data linear β and train exactly k* steps.
6. **Ensemble:** 5 networks per year and side, each with a different random start for the hidden weights (seeded by year, side and member). The forecast uses the mean of their log m. Averaging removes the luck of one random start.
7. **Evaluation:** as for the linear model.
   - Pooled FZ0 against the starting configuration, the linear model and B3, each with Diebold–Mariano.
   - The six pooled calibration tests on 2015–18, with 2012–14 shown alongside.
   - Diagnostics: k* for each refit, and the partial dependence of log m on each input in the last refit.
   - Named `nn_1|t_pool`, complexity 7 (item 6).
8. **Nothing is tuned.** These settings are fixed now. If the network loses, it loses, and it still enters the final selection in Phase 7 like every other candidate.

### Done (network)
- **`etr/learned.py`:**
  - FZ0 with its analytic gradient;
  - the network initialised at the linear model;
  - Adam;
  - the purged early-stopping split;
  - the ensemble;
  - `learned_forecasts(model="network")`.
  
  The linear path is unchanged: it reproduces its earlier results exactly.
- **141 tests (7 new).** They check that:
  - the gradient matches finite differences on both sides, for every parameter;
  - an untrained network is exactly the linear model it was given;
  - it learns a U-shaped effect (bigger moves either way widen the tails) that no linear multiplier can see, out of sample;
  - on pure noise it stays near the linear model (training the full 1,000 steps instead moves it six times further);
  - early stopping validates on the latest quarter of training dates, purged;
  - neither the walk-forward network forecasts nor the fits have look-ahead.
- **Mutation check: 46 bugs.** Six are new:
  - the network gradient missing 1/α;
  - the wrong tanh derivative;
  - the network not starting at the linear model;
  - the early-stopping split not purged;
  - the refit starting from the inner linear fit;
  - early stopping ignored.
- **`scripts/p6_network.py`:** a smoke run first (two years, one small network, results to scratch), then the full run (5 minutes).

### A property of the design, noticed in simulation before the run
- **Adam's first step has a fixed size.** Adam divides each step by the gradient's own running size, so its first step moves every weight by about the learning rate (0.01), whatever the gradient.
- **From the linear optimum, that step is noise.** At the fitted linear model the gradient of the linear part is close to zero, so one step nudges every coefficient and output weight by about 0.01 in directions set by noise.
- **Early stopping can still pick it** (k* = 1) when the nudge happens to help the inner validation set. In simulation with nothing to learn, this cost about 0.001 FZ0 out of sample.
- **Not changed:** the design was committed, and choosing a smaller learning rate now would be tuning. It matters for reading the results below.

### Results: the network (`results/p6_network.csv`, `results/p6_network_params.csv`, `results/p6_network.png`)
1 day, 2015–18, with 2012–14 in brackets. Gains are pooled FZ0 (positive = better) with one-sided Diebold–Mariano p.

| | vs `gjr_1\|t_pool` | vs the linear model | vs B3 | Fails (of 6) |
|---|---|---|---|---|
| learned linear | 0.012 (p 0.084) [−0.026] | | 0.036 [−0.048] | 2 |
| **network `nn_1\|t_pool`** | 0.010 (p 0.145) [−0.028] | **−0.002 (p 0.87) [−0.002]** | 0.034 [−0.050] | 2 |

1. **The network adds nothing.** It is slightly worse than the linear model in both windows. It fails the same two short-side tests: 97.5% breaches 3.09%, ES ratio 1.22.
2. **Early stopping barely lets it move from the linear model.**
   - Of 70 members (7 refits × 2 sides × 5), the median stopped after 4 steps and the longest after 45. 12 stopped at 0 steps and 13 at 1.
   - The U-shaped effect in the tests needed about 800 steps to learn.
   - Inner validation did improve (by 0.002 to 0.028) over those few steps. That came from shifting the level towards what the latest quarter of the training data wanted, and it did not carry into the forecast year.
3. **Read the partial-dependence figure with that in mind.** In the 2018 refit, 8 of the 10 members stopped after one step.
   - The solid curves are close to straight lines, and their differences from the dashed linear model are the one-step nudge, not learned shape.
   - The long side's trend-move slope even changes sign, a change of about 0.01 per sd.
4. **What it says.** At 1 day, with these inputs, about ten years and six markets, the information the inputs carry about tail risk is linear in log volatility: implied/realised vol, shock size, Monday. Even that is weak and unstable across windows. A network is not where the gain is.

### Where Phase 6 leaves the candidates for Phase 7
- **The early-warning overlay passed rule 4.3.** It enters as "learned + overlay" at 1 and 10 days.
- **The learned linear model, learned + overlay and the network all enter the selection as registered.** But each fails one or two pooled calibration tests on 2015–18, so as things stand the screen would keep their starting configurations. At 10 days the learned models are worse than their start.
- **The early warning itself is reported on the holdout** (Q5: Brier skill and reliability), whatever the selection does.

### Things I'm unsure about
- **The learned models fail through a level, not through the inputs.**
  - They learn a short-side constant from 2010–17 that was wrong for 2015–18.
  - The holdout includes 2021–22, far outside anything in training, where a level learned in calmer years could be badly off.
  - The starting configurations re-estimate their calibration point-in-time every year, and the multiplier does not.
- **A Brier skill of 0.04 is small.** The early warning's reliability looks good in its top decile, but 2019+ holds the most extreme gas volatility in the sample. That is the real test.
- **Early stopping on one validation block is noisy.** With a few steps, the network is mostly the linear model plus noise. A smaller learning rate would have made "nothing found" exact. It would not have changed the conclusion.

### Next: Phase 7 (the freeze)
1. Apply the selection rule (PROTOCOL 4.2 with A1) once over all candidates on 2015–18: single markets and books, 1 and 10 days, the learned models, the overlay and the network included.
2. Commit the frozen configuration and the holdout script, unrun.
3. Run it once on 2019+ and report, including the early warning's Brier skill and reliability.

---

## Session 6 (2026-11-23): Phase 5, portfolios. Done.

### Done
- **`etr/portfolio.py`:**
  - **The registered books** (PROTOCOL section 2):
    - P1 long basket, weights ∝ 1/vol (13% EUA to 20% TTF), about 22% annual vol;
    - P2 = −P1;
    - P3 TTF–NBP and P4 Brent–WTI spreads, equal risk per leg, about 6% vol each: one fifth of a leg, because each pair moves together;
    - P5 European gas vs oil, the legs carrying equal P&L risk, about 21% vol;
    - 50 random books R01–R50, fixed seed.
  - **Returns on the union calendar.** A closed market contributes nothing that day and its next return covers the gap; all six are open on 96.5% of days.
  - **Joint filtered historical simulation.**
- **How a book's return is defined.** A book is rebalanced daily to fixed weights of its value, so its daily return is Σ wᵢ(e^{rᵢ} − 1) and an h-day loss compounds those returns. Written as a log return, a book is just another one-sided "market", and the whole single-market engine applies unchanged.
- **Engine changes:**
  - Pooled calibration handles one-sided books: three pooled tests instead of six.
  - Simulated forecasts can drop their paths when only VaR, ES and the PIT are needed (about 70 MB per configuration otherwise).
- **125 tests.** New ones check:
  - the books against the protocol (1/vol weights, P2 = −P1, equal-risk legs, fixed random books);
  - the union calendar;
  - daily compounding of book losses;
  - that joint FHS keeps same-day dependence (a hedged spread of near-identical markets must simulate under a quarter of a leg's VaR);
  - that closed markets don't move in a simulation;
  - look-ahead;
  - that a year's residual pool ignores that year's returns.
- **The mutation check now injects 35 bugs, all caught.** New:
  - resampling markets independently;
  - ignoring closed markets;
  - reading volatility a day ahead;
  - weighting by vol instead of 1/vol;
  - a residual pool running past the cut-off;
  - selection without collapsing identical forecasts;
  - arch's tie-unsafe MCS elimination;
  - misaligned complexities in the selection table.
- **`scripts/p5_portfolios.py`:** P1–P5 at 1 and 10 days, the selection rule over P1–P5, the random books with the chosen methods, and a dependence check. Data after 2018 is dropped first; books holding TTF are evaluated from 2014.

### Decisions and why
1. **Two ways to forecast a book: its own history, or its markets jointly.**
   - The univariate engine on the book's return history is what most desks run: revalue today's book on past returns. With fixed weights, EWMA on the book's returns equals w′(EWMA covariance)w, so it also covers the RiskMetrics-covariance Gaussian baseline the plan listed.
   - Joint filtered HS uses each market's own volatility forecast and resamples whole days' residual vectors (only days when all six traded), so same-day dependence comes from the data. Session 1 found the joint tails too sparse to fit a copula.
2. **Joint filtered HS is run with every market scale model,** including implied vol, which exists for markets though not for books. At 10 days it uses the √10 or the term-structure variance spread evenly over the days.
3. **Each book lives on its own markets' calendar** (the union of *its* markets' trading days), not the six-market calendar. The first run put every book on the six-market calendar.
   - So the Brent–WTI spread had days when neither leg traded, its next-day loss was certainly zero, and joint FHS forecast an ES of exactly 0, which FZ0 rightly rejected ("FZ0 needs a positive ES").
   - A book does not "trade" on a day all its markets are closed. This changes nothing for P1, P2, P5 and the random books, which hold all six markets.
   - The simulation core became a separate function, so "a closed market does not move" is tested exactly: same seed, changing a closed market's weight changes nothing.
4. **The selection rule now treats identical forecasts as one model.** The second run then crashed inside the model confidence set.
   - For the books, weekday EWMA came out *identical* to plain EWMA. Empirical-Bayes shrinkage estimated the spread of true weekday effects across the five books as zero, so every factor shrank to exactly 1. That is itself a finding: a book mixes the European-gas Monday with the oil Wednesday, and they wash out.
   - Two identical loss series make the bootstrap variance of their difference zero, and arch's elimination step fails on the resulting NaN.
   - Identical forecasts are now collapsed to the simplest name before the confidence set, and the others flagged as duplicates. That is the complexity tie-break applied one step earlier.
   - No earlier phase had duplicates (the MCS would have failed the same way), so its results are unaffected.
   - Diebold–Mariano now returns "no difference" (t = 0, p = 1) when two forecasts' losses are identical on every date, instead of dividing zero by zero.
5. **Books are forecast long-only.**
   - The single-market engine produces long *and* short forecasts. For a book the "short side" is just another book (P1 short is P2), while joint FHS forecasts only the book itself.
   - So univariate configurations were being pooled over ten book-sides and screened on six calibration tests, against five and three for joint FHS: not a fair comparison. Every method now forecasts the book itself.
   - An end-to-end smoke run (two years, three scales, results to scratch) found this: it reported "3 of **100** random books". It also found that a baseline could legitimately be chosen at 10 days, which the random-books step didn't yet handle. Running the whole pipeline small before the full run (about an hour) is now the routine.
6. **The model confidence set is now tie-safe.** The next full run failed in arch's MCS when two *different* pairs of models tied exactly for the largest statistic: arch tries to eliminate both at once and breaks.
   - `etr.backtest` subclasses arch's MCS and changes only the elimination step:
     - take the first maximum, which is what arch does whenever the maximum is unique;
     - treat a zero-variance pair as no evidence of a difference;
     - stop once the models left are identical, so each keeps p = 1.
   - A test confirms it reproduces arch's p-values exactly on tie-free data and survives exact ties.
   - Phases 3 and 4 had no ties (arch would have crashed there the same way), so their results are identical under either implementation.
7. **A bug I introduced with the duplicate step, caught before anything was committed.**
   - The selection table mixed full Series with a `duplicate_of` Series covering only some configurations, so pandas sorted the index alphabetically. The complexity column, a plain list in the original order, no longer lined up: inside the rule, each configuration carried another's complexity.
   - The first completed run therefore chose `comb_sqrt10|skewt_mkt` (complexity 7) at 10 days, although B3 (complexity 1) passed every step.
   - The inconsistency was visible only because the script recomputes complexity for its own table.
   - **Fixed:** every column is now indexed by configuration. A new test uses names out of alphabetical order with a duplicate present, and fails on the old code; a mutation was added.
   - Phases 3 and 4 are unaffected (their results predate the duplicate step). Phase 5 was re-run.

### Results (books P1–P5, validation 2015–18; 2012–14 in brackets)
| | 1-day | 10-day |
|---|---|---|
| Configurations (duplicates collapsed) | 54 (9 duplicates: weekday EWMA = EWMA for books) | 108 (19 duplicates) |
| In the 10% confidence set | 37 | 69 |
| Also no worse than B3 and pass the three calibration tests | 20 | 43 |
| **Chosen** | **`ewma_1\|t_mkt`: EWMA on the book, per-book Student-t.** Complexity 2; FZ0 gain over B3 0.009 (t = 1.3) [+0.002] | **B3 itself: calibrated EWMA-normal × √10.** It passes everything, and nothing simpler exists. |
| Best point estimate | combination + per-book t, 0.015 (t = 1.8) [−0.008] | GJR √10 + pooled GPD, 0.036 (t = 2.1) [−0.115] |

What it says (`results/p5_configs_1d.csv`, `results/p5_configs_10d.csv`, `results/p5_configs.png`):
1. **For books, the volatility model matters far less than for single markets.**
   - EWMA on the book is statistically tied with GJR and the combination, and it is the only one of them not worse than B3 in 2012–14.
   - Diversification smooths the book's volatility dynamics, and the book's own EWMA tracks its changing correlations.
2. **Fat tails still matter at 1 day.**
   - B3 (normal) fails two of the three pooled tests: 99% breaches 1.38% and ES ratio 1.22.
   - EWMA + t passes them (1.05%, 0.97).
   - Per book, B3 is rejected on the TTF–NBP spread by every 97.5% ES test.
3. **At 10 days the honest answer is "keep calibrated EWMA".** B3 passes all three tests, and no candidate is detectably better (the best is 0.036 with t = 2.1, and −0.115 in 2012–14). The A1 guard made this answer possible; without it, historical simulation would have been the 10-day choice here too.
4. **Joint filtered HS loses for spreads, not for outright books** (the per-book comparison with GJR scales against EWMA + t on the book, 2015–18; positive FZ0 difference = joint worse):

   | Book | FZ0 difference | 99% VaR, univariate / joint |
   |---|---|---|
   | P1 long basket | **−0.046** (joint better) | 3.5% / 3.3% |
   | P5 gas vs oil | −0.017 (joint better) | 3.4% / 3.0% |
   | P2 short basket | +0.023 | 3.5% / 3.2% |
   | P3 TTF–NBP spread | +0.097 | 1.0% / 1.3% |
   | P4 Brent–WTI spread | **+0.417** | 0.9% / 1.4% |

   - **The cause is dependence drift** (`results/p5_dependence.csv`). The correlation of Brent's and WTI's standardised daily moves was 0.76–0.87 in 2011–14 (the Cushing glut) and 0.93–0.98 in 2015–18.
   - Joint FHS resamples residual vectors from the whole training history, so it carries the loose years into the tight ones and overstates spread risk by about half. A model on the book's own returns adapts to the current relationship. TTF–NBP drifts less (0.83–0.96).
   - Pooled over P1–P5, the spreads dominate, so joint FHS is out of the confidence set at both horizons (−0.08 to −0.10 at 1 day, −0.11 to −0.17 at 10 days). Its average breach rates look fine (1.1–1.2% at 99%), because it is too wide on spreads and slightly tight on outright books.
5. **The chosen 1-day configuration per book:** no Kupiec, Christoffersen, DQ, Acerbi–Székely or Du–Escanciano rejection at 5% in any book, and no red-zone window. McNeil–Frey rejects the TTF–NBP spread (p = 0.013, unadjusted); that book is also its weakest elsewhere (99% breaches 1.6%).
6. **Random books (P6):** with the chosen methods, 1 of 50 books (1-day) and 3 of 50 (10-day, non-overlapping) fail exact Kupiec at 99%. Under a correct model the 95% binomial range is 0–5. Pooled breach rates: 1.00% / 2.58% at 1 day, 1.32% / 2.79% at 10 days.

### Things I'm unsure about
1. **Equal pooling over P1–P5 gives the two spreads 40% of the weight.** That is what the protocol registered, and spreads are where a risk engine earns its keep. But it means one book (P4) decides the joint-vs-univariate comparison; the per-book table shows both sides.
2. **Joint FHS with a rolling (rather than expanding) residual pool would probably fix the spread problem.** It isn't a registered candidate; adding it now would be tuning on the validation window. It is a natural robustness check for the write-up.
3. **The book choices differ from the single-market choices** (EWMA + t, not GJR + t). That is expected: books average away the dynamics GJR models. The protocol chose per horizon and per level (markets vs books), so the engine is really three configurations, not one.
4. **Phase 5 took five full runs.** Each failure found a real gap: the book calendar, duplicate forecasts, two-sided books, MCS ties, misaligned complexities. All are fixed and tested, and none touched the test window. The smoke run is now routine before any long run.

### Next: Phase 6 (learned model and stress early-warning)
1. **Learned model:**
   - (a) a linear model of VaR and ES multiples on scale-free inputs (vol state, weekday, implied/realised ratio, trend strength, curve slope), fitted by minimising FZ0;
   - (b) a small network with the same inputs, only if (a) helps.
2. **Early warning:** P(next-21-day vol ≥ 1.5× / 2× EWMA), judged by Brier skill against a vol-state logistic baseline, with reliability tables.
3. **Then the freeze:** the rule applied once over all candidates (markets and books, 1 and 10 days), the configuration committed, and the holdout script committed unrun (Phase 7).

---

## Session 5 (2026-11-18): Phase 4, the 10-day horizon. Done.

### Done
- **`etr/engine.py` gains three ways to forecast a 10-day loss:**
  - **√10:** the 1-day engine scaled. Variance is 10 × the 1-day forecast and the shape is the daily one; this is the classic Basel scaling.
  - **Term structure:** each scale model's own calibrated 10-day forecast, with a shape fitted to overlapping in-sample **10-day** residuals whose windows ended before the forecast year. The shape then carries whatever happens inside the horizon: rolls, volatility mean reversion, autocorrelation.
  - **GJR path simulation:** filtered historical simulation along GJR-GARCH paths (Barone-Adesi, Giannopoulos & Vosper 1999).
    - 2,000 ten-day paths per origin.
    - Each day's shock is a resampled in-sample GJR residual (from the same market, or pooled), and the variance is updated by the GJR recursion, so a fall raises the volatility of the rest of the path.
    - Paths are scaled by the GJR 10-day calibration.
- **Complexity (PROTOCOL 4.1):** √10 adds nothing; a term structure or path simulation adds 1.
- **113 tests.** New ones check:
  - the √10 identity in log space;
  - simulated 10-day variance against the analytic GJR term structure (within 2%);
  - the leverage direction (positive γ skews 10-day returns left, negative γ right);
  - the path calibration;
  - in-sample 10-day residuals having mean square exactly 1;
  - look-ahead for term and path forecasts;
  - the 10-day residual purge (a January shock can't move that year's shapes);
  - the A1 guard (a noisy, shortlisted model worse than B3 is excluded; B3 is chosen when nothing beats it).
- **The mutation check now injects 27 bugs, all caught.** New: 10-day residual windows running past the cut-off, the leverage sign flipped in the paths, uncalibrated paths, √10 and term scales swapped, and the selection rule without the A1 guard.
- **`scripts/p4_ten_day.py`:** 128 configurations plus the baselines on 2012–18 (data after 2018 dropped first), and the selection rule on 2015–18.

### Decisions and why
1. **10-day shapes are fitted to 10-day residuals, not daily ones.** Summing ten days thins the tails: on Brent and NBP in 2016 the pooled t's ν was 9.6 for 10-day residuals against 6.4 daily. A daily shape scaled by √10 therefore overstates the 10-day tail. That is exactly what the √10 candidates will show if it matters.
2. **Path simulation is GJR only.** It needs a variance recursion, and GJR is the one model with a meaningful one: EWMA's is fixed, and HAR and the combinations are direct forecasts. The shock pool is filtered-HS style, so the shocks' fat tails and asymmetry come from the data.
3. **Scoring uses every daily origin; calibration uses non-overlapping windows** (PROTOCOL Q3). Phase 1 showed Diebold–Mariano holds its size on overlapping FZ0 differences (3–6%) but breach tests don't on overlapping windows.

### The registered rule chose historical simulation; Amendment A1
**What the first run showed.** Applied as registered on 2015–18, the selection rule chose **historical simulation** as the 10-day engine.
- It scored worse than B3: mean FZ0 0.135 higher in 2015–18, 0.326 higher in 2012–14.
- It was in the 10% model confidence set only because its 10-day losses are too noisy to reject with four years of overlapping windows. Phase 1's power analysis predicted this ("beyond anything seen in development").
- It passed the six non-overlapping calibration tests, which have little power with about 100 windows.
- As the simplest shortlisted configuration (complexity 3), it won.

**Its breach rates by market state show why it's a poor choice.** At 99% (expected 1%) it breached 0.1% of the time in calm markets and **3.4% in turbulent ones**. Its 500-day window is still full of calm days when a crisis starts.

**Oliver's decision (2026-11-22): add a guard, recorded as Amendment A1 in PROTOCOL.md section 10.**
- A configuration is eligible only if its validation mean FZ0 is no worse than B3's. B3 itself is always eligible.
- The 1-day choice is unchanged.
- This rule was changed after seeing what it picked on the validation window. It is labelled as such and made before the freeze; no 2019+ data has been seen.
- Alternatives considered:
  - keeping historical simulation;
  - requiring the 10-day engine to use the 1-day engine's model, which would have picked GJR √10 + pooled t.
- The first run's diagnostics then crashed on a date-slicing bug (fixed). The re-run reproduced the first run exactly; both scripts were then re-run under the amended rule.

### Results (validation 2015–18; 2012–14 in brackets)
| | Configurations |
|---|---|
| Built | 126 scale × shape (63 by √10, 63 by term structure) + 2 GJR path simulations + historical simulation + RiskMetrics × √10 |
| In the 10% model confidence set | 84 of 130 (much wider than at 1 day: ten-day losses are noisier) |
| Pass all six non-overlapping calibration tests | 103 of 130 |
| **Chosen (amended rule)** | **`har_sqrt10\|t_mkt`: HAR scale × √10, per-market Student-t from daily residuals.** Complexity 4; FZ0 gain over B3 0.043 (t = 2.4) [2012–14: −0.054] |

- **Other complexity-4 survivors:** HAR √10 + pooled t (0.043), GJR term + normal (0.042), GJR √10 + t (0.032–0.033).
- **Best point estimates:** implied-vol term structure + t (0.067), HAR term + pooled filtered HS (0.066). GJR path simulation scores 0.059 (pooled shocks) and 0.057 (per-market shocks).

What the table says (`results/p4_configs.csv`, `results/p4_configs.png`):
1. **Term structure vs √10 is not settled.**
   - For the same scale and shape, the term structure beats √10 in 51 of 63 pairs on 2015–18 (by 0.009 on average), but **loses in 59 of 63 on 2012–14** (by 0.039).
   - The early-year 10-day calibrations rested on two to four years of data, including the turbulent 2010–11. So the term structures' advantage is not stable, and the rule's preference for the simpler √10 version costs nothing dependable.
2. **Normal tails are much less of a problem at 10 days than at 1 day.** Summing ten days thins the tails: e.g. the implied-vol combination's term structure with a normal shape (0.056) passes all six tests.
3. **2012–14 is a warning.** Nearly every GJR- and HAR-based 10-day configuration is worse than B3 there (−0.18 to −0.05), from refits on two to four years of data; implied-vol-based ones are about even (−0.06 to +0.02). The test window's refits have 9+ years, but the 10-day ranking evidence is fragile whichever rule is used.
4. **Calibration by market state** (`results/p4_vol_state.csv`; pooled 99% breach rates, expected 1%):

   | | Calm | Middle | Turbulent |
   |---|---|---|---|
   | Historical simulation | 0.1% | 2.1% | 3.4% |
   | Calibrated EWMA × √10 (B3) | 2.2% | 2.3% | 0.8% |
   | **HAR √10 + per-market t (chosen)** | 1.4% | 1.8% | 0.5% |
   | GJR √10 + pooled t | 1.4% | 1.8% | 0.4% |
   | Direct 10-day HAR + pooled t | **0.8%** | 1.9% | 1.0% |

   - The scale-based models keep Phase 2's mild bias: volatility mean-reverts within ten days, so they are a little low in calm states and a little high in turbulent ones.
   - The direct 10-day HAR is the most balanced. It is complexity 5, in the confidence set and passing, but not the simplest.
5. **The chosen configuration's per-market tests** (`results/p4_supporting.csv`): 99% breaches 1.2% and 97.5% breaches 3.4% (overlapping, pooled). Unadjusted Kupiec on non-overlapping windows rejects in no market-side (B3 one, historical simulation two). With about 100 windows per market-side, these per-market tests have little power.

### Things I'm unsure about
1. **The 10-day choice is the least secure result so far.**
   - The confidence set is wide, the calibration tests are weak, and the term-vs-√10 comparison reverses between windows.
   - The test window's 10-day verdict (PROTOCOL Q3) will mostly answer "is it calibrated", not "is it better".
2. **Amendment A1 was made after seeing the rule's output.** It is principled: an engine should never be chosen if it looks worse than the default it will be tested against. But it is a post-hoc change and is labelled as one.
3. **The vol-state bias persists at 10 days.** A learned model with a vol-state input (Phase 6) is the natural place to try to remove it; the direct 10-day HAR already partly does.

### Next: Phase 5 (portfolios)
1. The registered books P1–P6 (long and short baskets, TTF–NBP and Brent–WTI spreads, European gas vs oil, 50 random books) on the union calendar.
2. Methods:
   - the univariate engine on each book's own P&L history;
   - joint filtered historical simulation (each market's scale × resampled same-day residual vectors);
   - baselines applied to the book (historical simulation, RiskMetrics, calibrated EWMA).
3. The selection rule over P1–P5 on 2015–18, at 1 and 10 days.

---

## Session 4 (2026-10-24): Phase 3, tail shapes and the 1-day engine. Done.

Oliver kept the weekday model as registered (no amendment).

### Done
- **Shapes for standardised residuals z = r / σ̂ in `etr/tails.py`.**
  - All share a scipy-like interface, so `scale_shape_forecast` takes any of them.
  - **Student-t:** symmetric fat tails, one parameter.
  - **Hansen skewed-t (arch's `SkewStudent`):** fat tails plus asymmetry, mean 0 and variance 1 by construction; λ < 0 means falls are fatter.
  - **Filtered historical simulation:** the residuals themselves, with the same quantile convention as historical simulation, an exact Acerbi–Tasche ES, and breach ⇔ u ≤ α.
  - **Peaks-over-threshold:** empirical body, generalised Pareto beyond each side's 10% quantile (McNeil & Frey).
  - **Each comes per market and pooled.** Pooled versions share tail thickness across markets (one ν; one η with market-specific λ; one ξ across the 12 market-sides with market-side thresholds and scales). Pooled filtered HS pools fully, so its asymmetry is common to all markets.
- **`etr/engine.py`:**
  - Each year's shape is fitted to that year's in-sample residuals: the scale model's forecasts from its *current* parameters over its training origins. Calibration makes their mean square exactly 1 (tested).
  - Year-Y forecasts combine that shape with the year-Y scale forecasts.
  - It also holds the selection rule (PROTOCOL 4.2) and the complexity order (4.1).
- **`etr/scale.walk_forward(keep_insample=True)`** returns those in-sample forecasts.
- **103 tests.** They cover:
  - every fitted shape recovering the 1% quantile and ES of a known asymmetric distribution (skewed-t with λ = −0.3) on both tails within 5%;
  - the symmetric t provably missing that asymmetry;
  - skewed-t and pooled-GPD parameter recovery;
  - quantile and probability functions inverting each other;
  - the GPD joining the empirical body at its thresholds;
  - exact filtered-HS ES;
  - forecast concatenation;
  - engine look-ahead, including a first-week-of-year shock;
  - the selection rule's logic.
- **The mutation check now injects 20 bugs.**
  - Phase 3 adds six: residuals past the cut-off, the skewed-t's upper tail read from the wrong end, the GPD's tails swapped, filtered-HS ES without its fractional weight, shapes fitted on the forecast year, and pooled skewed-t forcing one asymmetry.
  - The first run missed "shapes fitted on the forecast year". Because in-sample forecasts stop at the training cut-off, that bug leaks only one return (the first trading day of the year). A first-week shock test now catches it.
- **`scripts/p3_tails.py`** builds all 63 configurations (7 scales × 9 shapes) plus the baselines on 2012–18, and applies the selection rule on 2015–18. Data after 2018 is dropped first.

### Decisions and why
1. **Shapes are fitted to in-sample residuals from the current parameters.**
   - This is the standard filtered-HS construction, and the same one as the calibration, so the shape describes exactly the forecasts it will be combined with.
   - The cost: a fitted model's in-sample residuals can be a little thinner-tailed than its true forecast errors. The calibration screen in the selection rule checks this out of sample.
2. **The GPD threshold is each side's 10% quantile, and ξ is restricted to (−0.5, 1).**
   - That's the McNeil–Frey choice, fixed before any results.
   - On t(5) data the fitted ξ is about 0.11 rather than the asymptotic 0.2: at a 10% threshold the t tail isn't yet in its limiting form. The 1% quantile and ES still come out within 1%, and those are what matter.
3. **This selection is provisional.** The learned models and the stress overlay (Phase 6) join the candidate set later. The rule is applied once more over all candidates at the freeze.

### A design fix made after seeing 2012–14 results (development data)
The first full run produced one absurd score: per-market GPD with the weekday-EWMA scale lost 1.61 FZ0 in 2012–14, about 50 times anything else. Two design flaws, both caused by small samples:
1. **Negative tail indices.**
   - Per-market GPD fits on two to four years of data estimated ξ < 0 in 14 market-years. A negative ξ puts a *maximum* on possible losses, so the next big move is called impossible.
   - Example: WTI's −10% on 26 Nov 2014, OPEC's Thanksgiving decision, got a PIT of 1.6 × 10⁻⁵.
   - **Fix:** ξ is restricted to [0, 0.5). ξ ≥ 0 means no finite maximum loss; ξ < 0.5 means finite variance, which unit-variance residuals require.
2. **Short-side ES exploding.**
   - A short's loss e^R − 1 has *infinite* expectation under any power-law tail in R, so ES was set by numerically extreme quantiles: EUA short on 17 Apr 2013 got ES = 2.6 × 10⁴⁵.
   - **Fix:** standardised moves are capped at ±50σ in ES integration and in simulated draws. The largest move in the data is 13σ, so realistic tails are unaffected.

**Effect:** validation-window results are unchanged to four decimals, and so is the selection. The 2012–14 outlier is gone (−1.61 → +0.033). One unit test and two mutations cover the fixes; the mutation check now injects 22 bugs.

### Results: the selection rule on 2015–18 (provisional)
| | Configurations |
|---|---|
| Built | 63 (7 scales × 9 shapes) + historical simulation + RiskMetrics; calibrated EWMA-normal (B3) is `ewma_1\|normal` |
| In the 10% model confidence set | 45: every non-EWMA scale with every shape. **All EWMA-based configurations are out, whatever the shape**, as are both other baselines. |
| Also pass all six pooled calibration tests | 40: every shortlisted fat-tailed configuration. The five shortlisted normal-shape ones fail 2–5 tests each. |
| **Chosen (simplest survivor)** | **`gjr_1\|t_pool`: GJR-GARCH-t scale, pooled Student-t shape.** Complexity 4; FZ0 gain over B3 0.0245 (t = 2.8). |

- **The choice was nearly a coin flip at its complexity.** Four survivors share complexity 4: GJR or HAR, with a pooled or per-market t. GJR with the pooled t has the lowest mean FZ0, by 0.00002 over the per-market t and by 0.002 over HAR.
- **The best point estimate is the implied-vol combination with pooled GPD tails** (gain 0.0325, t = 4.1). The gap to the chosen configuration (0.008) is below the 0.010 the validation window can detect, so the rule declines to pay for complexity it can't justify.

What the full table says (`results/p3_configs.csv`, `results/p3_configs.png`):
1. **Fat tails matter, and they fix calibration.**
   - Replacing the normal with any fat-tailed shape adds 0.005–0.011 FZ0 for every scale.
   - Normal-shape configurations fail 2–5 of the six pooled calibration tests; fat-tailed ones with a non-EWMA scale fail none.
2. **Which fat-tailed shape hardly matters.** Within a scale, the eight fat-tailed shapes differ by at most 0.0025 FZ0 (0.0014 for the implied-vol combination). As the Phase 1 power analysis predicted, four years can't tell a t from a skewed-t from a GPD at the 97.5% level.
3. **The scale matters more than the shape.**
   - EWMA scales stay outside the confidence set whatever the shape (gain ≤ 0.007).
   - The implied-vol combination leads for every shape, in both windows (0.031–0.0325 in 2015–18; 0.031–0.037 in 2012–14).
4. **The chosen configuration's supporting tests** (12 market-sides, 2015–18; `results/p3_supporting.csv`):
   - **No Holm-adjusted rejection** in Kupiec (99%, 97.5%), Christoffersen, DQ with weekdays (99%, 97.5%), Acerbi–Székely, Du–Escanciano or McNeil–Frey. No 250-day window in the Basel red zone.
   - For comparison, calibrated EWMA-normal has 8 Holm rejections (4 McNeil–Frey, i.e. thin tails; 3 DQ; 1 Du–Escanciano) and historical simulation 29.
   - **Weak spots (unadjusted):** oil long positions run hot at 97.5% (Brent 3.7%, WTI 3.5%; Acerbi–Székely p = 0.016 and 0.039). NBP short fails DQ (p = 0.005), the weekday effect again. A symmetric t can't give oil a heavier left tail; the pooled skewed-t can, and it is shortlisted and passes, but it ranks one step more complex.
5. **GJR was worse than B3 in 2012–14** (gain −0.022, t = −1.1), from refits with only 2–4 years of data. That can't happen in the test window, where refits have 9+ years.

### Things I'm unsure about
1. **Parsimony vs point estimate.** The registered rule picks GJR + t over the implied-vol combination + GPD, whose point estimate is 0.008 better and more stable across both windows. Preferring the latter now would be a departure from the protocol.
   - The final selection happens once more at the freeze, after the learned models join, under the same rule.
   - The test window will show both descriptively (the confidence set over all candidates, PROTOCOL Q2).
2. **Shapes are fitted on in-sample residuals.** Out-of-sample calibration on 2015–18 passes, so this looks harmless here.
3. **Short-side ES is a modelling convention past ±50σ.** In theory it is infinite under power-law tails. That's worth a sentence in the write-up, because any risk engine that maps log returns to P&L faces it.
4. **The oil long side is the weakest calibration point.** If the test window shows oil long breaches, the skewed-t alternative is the one to look at descriptively.

### Next: Phase 4 (10-day)
1. Shapes for 10-day standardised residuals (from each model's own 10-day forecast), against √10 × the 1-day engine and multi-step simulation.
2. The 10-day selection rule on 2015–18 (non-overlapping calibration tests, overlapping FZ0).
3. Revisit the vol-state bias found in Phase 2: 10-day forecasts too low in calm states.

---

## Session 3 (2026-10-24): Phase 2, scale models at 1 and 10 days. Done.

### Done
- **`etr/scale.py`: the seven scale models the protocol lists.**
  - The models: calibrated EWMA (= baseline B3), weekday EWMA, GJR-GARCH-t, HAR, implied vol, and two equal-weight combinations (`comb` = weekday EWMA + GJR + HAR; `comb_iv` adds implied vol).
  - Each gives a 1-day forecast, a √10 version, and its own 10-day term structure.
  - Walk-forward with annual refits on data up to the previous year-end (expanding from 2010).
  - Point-in-time calibration of every model, horizon and year, from the model's current parameters run over its training window.
  - Ported from energy-vol-targeting: EWMA, GJR fitting and multi-step forecasts, HAR components and purging, calibration from current parameters.
- **`etr/tails.scale_shape_forecast` now takes the h-day variance directly**, so a term structure can replace √h. The Phase 1 baseline outputs are byte-identical after the change.
- **87 tests** (12 new). They cover:
  - GJR recovering a *negative* asymmetry, and its multi-step forecasts matching the recursion;
  - the QLIKE fit recovering known coefficients and being exactly calibrated in-sample;
  - weekday factors finding a planted Monday effect and shrinking noise;
  - the implied-vol filter and fallback;
  - combination arithmetic;
  - the EWMA candidate equalling B3 exactly;
  - walk-forward look-ahead, and that a year's fits ignore that year's returns.
- **The mutation check now injects 14 bugs; all are caught.** The six new ones: no HAR purge, GJR fitted on the forecast year, calibration or weekday factors seeing the forecast year, the origin's weekday used instead of the target's, and no implied-vol fallback.
- **`scripts/p2_scale.py`** evaluates every model on 2012–18 (data after 2018 dropped first) with a normal shape. Forecasts are cached in `data/processed/` for Phase 3.

### Decisions and why
1. **HAR is fitted by minimising QLIKE, not by least squares on log variance.**
   - With daily squared returns as the target, log(r²) is undefined on zero-return days and extremely noisy, and least squares on r² is dominated by a few huge days.
   - QLIKE for a log-linear variance is convex, so Newton's method finds the optimum exactly, and the fit is calibrated in-sample by construction.
   - A separate fit on 10-day squared returns gives a direct 10-day HAR.
   - The fitted weight on yesterday's squared return is about zero in every market. One day's r² is noise; the 5-, 22- and 66-day averages carry the information.
2. **Weekday factors use the last five years, shrunk toward 1 by empirical Bayes across all markets.** The prior spread of true effects is estimated from the data, so nothing is tuned.
   - A unit test showed how noisy they are: five years of fat-tailed data give each factor a standard error of 0.1–0.2. A planted 1.6× Monday effect was not detectable over two forecast years; 2× over six was.
3. **Implied vol and its EWMA fallback are calibrated separately.** Implied vol needs shrinking (a variance risk premium: c = 0.69–0.97) while EWMA needs scaling up (1.04–1.22). One constant for a mix of the two would be wrong for both.
4. **No candidate was dropped on validation results.** All of them go to Phase 3, where the protocol's rule chooses among full scale × shape configurations.

### Results (validation 2015–18; 2012–14 in brackets where it differs)
**1-day, normal shape:** pooled FZ0 gain over calibrated EWMA at α = 2.5%, with t-statistics. The minimum detectable effect is about 0.010.

| | comb_iv | comb | GJR | implied vol | HAR | weekday EWMA |
|---|---|---|---|---|---|---|
| FZ0 gain | **0.024 (t 4.8)** | 0.019 (4.2) | 0.016 (2.1) | 0.017 (1.5) | 0.014 (1.6) | −0.005 (−0.8) |
| QLIKE ranking | same order: comb_iv best (t 6.4) | | | | | none |
| 2012–14 | | | worse (t −1.3) | | worse | **better (t 3.2)** |

- **The combinations are best and the most stable across both windows.**
- **Calibrated EWMA (B3) and weekday EWMA are outside the 10% model confidence set; every other model is inside.**
- **GJR and HAR lose to EWMA in 2012–14.** Their early refits had only 2–4 years of data, as the previous project found. From 2015 they have 5+ years, and the test window will have 9+.
- **No scale model fixes 1-day calibration with a normal shape.**
  - Long-side 99% breaches run at 1.4–1.7% for every model, and long-side ES is 30–45% too deep.
  - The better-scoring scales fail slightly *more* often.
  - So the extreme tail is a **shape problem**, which is exactly Phase 3's job. The scale's job is accuracy.
- **Weekday factors fix European gas but hurt oil.**
  - European-gas Monday realised/forecast variance goes from 1.32 to 1.00 in 2015–18 (2.20 to 1.74 in 2012–14).
  - But oil inherits stale factors: a Thursday effect from 2011–14 that has since vanished (oil Thursday ratio 0.71).
  - Net validation gain: none. In 2012–14, when the effects were fresh, a clear gain.
  - DQ weekday failures fall from 5 of 12 market-sides to 3–4.

**10-day:**
- **Every model's own term structure beats its √10 version.**
  - FZ0 gains: implied-vol term 0.063, comb_iv term 0.056, HAR term 0.046, comb term 0.045, GJR term 0.042, flat EWMA with 10-day calibration 0.016.
  - The 10-day minimum detectable effect is about 0.026.
- **Calibration:** with a normal shape, the EWMA, weekday-EWMA, GJR and comb_iv term structures pass all six pooled non-overlapping tests; √10 calibrated EWMA fails two.
- **The 10-day calibration scales say why.** Realised 10-day variance is 1.2–1.8× ten times the EWMA variance in TTF, NBP and EUA (positive autocorrelation, as session 1 found), and about 1.0 in HH.
- **The vol-state bias survives:** even term structures are too low in calm and middle states (realised/forecast sd 1.04–1.17) and slightly high in turbulent ones (0.88–1.03). The direct 10-day HAR is best in calm states (1.04). This is Phase 4's problem.

**Parameters** (`results/p2_scale_params.csv`):
- GJR asymmetry is negative for TTF, NBP and HH (−0.024 to −0.036) and positive for Brent, WTI and EUA (+0.05 to +0.07). Persistence is about 1.000 in TTF, NBP and EUA.
- HH's conditional tails are thin (Student-t ν ≈ 20); the others' ν is 5–8.
- The implied-vol filter replaced 3 prints in 2012–18 (all HH); no fallback was needed.

### Things I'm unsure about
1. **The weekday model's window may be the wrong design.** Effects drift, so a five-year window carries stale ones (oil Thursday).
   - A design that only uses the structural weekend effect (European gas Mondays, weather updates) might work better.
   - Choosing it now would be tuned on the validation window, so I have not changed anything. It is a possible amendment, for you to decide; the protocol allows amendments decided on development data.
2. **The 1-day gains are real but small,** about 1–2× the minimum detectable effect, so the test window may not confirm them.
3. **Combinations use equal weights by design.** Fitted weights would have to be estimated on the same few years.
4. **For TTF, NBP and EUA, `comb_iv` is just `comb`:** there are no options data for them in 2012–18, so implied vol falls back to EWMA.

### Next: Phase 3 (tail shapes and the 1-day engine)
1. **Shapes on the standardised residuals of each scale** (in-sample, from current parameters, point-in-time):
   - Student-t;
   - Hansen skewed-t;
   - filtered historical simulation;
   - peaks-over-threshold GPD tails.
   Each is pooled across markets with market-specific asymmetry, and also per market.
2. **Tests:** synthetic skewed fat-tailed data with known quantiles and ES; GPD recovering ξ; look-ahead.
3. **Run the protocol's selection rule (§4.2) on 2015–18** over all scale × shape configurations, and report the shortlist, the calibration screen and the chosen 1-day configuration.

---

## Session 2 (2026-10-24): Phase 1, the yardstick and the pre-registration. Done.

Oliver approved the session 1 plan as proposed, including its defaults:
- the semi-blind 2019→ test window;
- long and short positions evaluated separately;
- 1.5× as the main early-warning event;
- the proposed portfolios;
- VaR 95/97.5/99% with ES 97.5%.

### Done
- **`etr/backtest.py`, the evaluation toolkit:**
  - exact Kupiec;
  - Christoffersen and Engle–Manganelli DQ with Monte Carlo p-values (DQ takes extra regressors, e.g. weekday dummies);
  - Basel traffic light;
  - ES tests: Acerbi–Székely Z2 (simulated under the model), Du–Escanciano, McNeil–Frey;
  - the FZ0 joint VaR–ES score and tick loss;
  - Diebold–Mariano, the model confidence set, Holm;
  - pooled coverage and ES tests;
  - a non-overlapping window selector on a calendar grid shared by all markets.
- **`etr/tails.py`:**
  - unit long/short losses from contract-consistent returns, using the exact simple-return mapping (no log approximation);
  - a `Forecast` object carrying VaR, ES, the PIT and a sampler, so every test sees the same distribution;
  - scale × shape forecasts, with ES by Gauss–Legendre quadrature on the quantile function (accurate to 1e-10 against the closed form);
  - historical simulation.
- **`etr/scale.py`:** EWMA and its point-in-time calibration.
- **Three baselines, fixed before any model exists:** `hs500`, `riskmetrics`, `ewma_cal`.
- **75 tests**, all on synthetic data with known answers or as look-ahead perturbations. `scripts/mutation_check.py` injects eight realistic bugs (EWMA peeking a day ahead, calibration using its own year, an off-by-one forward return, a shifted HS window, a PIT on the wrong tail, FZ0 without 1/α, a bootstrap that doesn't impose the null, Kupiec with the wrong distribution); **each is caught**. The first run caught only six. The PIT-direction and Kupiec tests were too weak and have been strengthened.
- **`scripts/p1_test_size.py`:** size and power of every registered test by simulation (`results/p1_test_size.csv`).
- **`scripts/p1_baselines.py`:** the baselines on 2012–18 through the whole toolkit (`results/p1_baselines_*.csv`). It drops all data after 2018 before computing anything.
- **[`PROTOCOL.md`](PROTOCOL.md) registered in commit `e636450`**, before any tail model exists. Any later change goes in its section 10 as a labelled amendment.

### Decisions and why
1. **Small-sample p-values throughout.**
   - At 99% a year has about 2.5 expected breaches, and the χ² approximations are poor: χ²-Kupiec has size 5.5% at n = 1,000, the exact version 4.3%.
   - So Kupiec is exact (binomial), and Christoffersen and DQ are Monte Carlo under iid Bernoulli hits (Dufour 2006).
2. **Pooled tests bootstrap the PITs by date.**
   - Each market's PITs are replaced by their exact uniform ranks, which imposes "the model is right" while keeping the observed dependence between markets on the same day; whole dates are then resampled.
   - TTF–NBP and Brent–WTI breach together, so stacking their hits would double-count. A HAC t-test on the per-date mean ran at 7.4% size at 99%; the PIT bootstrap at 5.0%.
3. **10-day calibration tests use non-overlapping windows; 10-day ranking uses all windows.**
   - Overlapping 10-day hits are autocorrelated by construction. For one market at 99%, every HAC variant tried rejected a correct model 13% of the time. Pooled HAC and block bootstraps ran at 7–10%.
   - The mean of rare, clustered events is too skewed for a normal approximation with about 200 independent windows. Non-overlapping windows are independent under the null, so their tests are exact.
   - Diebold–Mariano on overlapping FZ0 differences keeps its size (3–6% across the simulations, 20 lags), because loss differences are continuous.
4. **FZ0 for ranking.** It is the Fissler–Ziegel member whose differences are unchanged by rescaling, so it can be pooled across markets and regimes (the role QLIKE played for variance).
5. **Selection rule (PROTOCOL §4.2):** the model confidence set on validation FZ0, then a calibration screen, then the simplest survivor.
   - I chose "simplest in the confidence set" over "lowest point estimate" because validation has 1,031 days and the minimum detectable effect between similar models is about a 9% scale error. A lower point estimate would mostly reflect noise.
   - The calibration screen makes selection serve the primary question (is it calibrated?), not only ranking.

### Results (development data only)
**Baselines on the 2015–18 validation window** (`results/p1_baselines_*.csv`):

| | hs500 | riskmetrics | ewma_cal |
|---|---|---|---|
| Pooled FZ0, 1-day, α = 2.5% (lower is better) | −2.68 | −2.87 | **−2.88** |
| Long 99% breach rate (pooled p) | 1.3% (0.07) | 1.8% (0.000) | 1.4% (0.008) |
| Short 99% breach rate (pooled p) | 1.2% (0.15) | 1.4% (0.010) | 1.2% (0.20) |
| Pooled ES 97.5%, long / short (p) | 0.006 / 0.004 | 0.000 / 0.002 | 0.018 / 0.16 |
| Market-sides failing DQ at 99% | 11 of 12 | 8 of 12 | 5 of 12 |

- **Calibrated EWMA ranks first** and is the only baseline in the 10% model confidence set at both horizons and both levels. Historical simulation is far behind at 1 day (FZ0 +0.20, p < 0.001); at 10 days the gap is not significant (p = 0.20).
- **No baseline is calibrated.**
  - Every one fails somewhere, mainly on the long side and on ES: oil's heavy left tail, as session 1 found.
  - Calibrated EWMA's short side passes.
  - DQ failures for calibrated EWMA come from European gas and EUA, consistent with the weekday effects.
- **So there is room for the tail model, and the bar is calibrated EWMA, not RiskMetrics or historical simulation.**
- **What the test window can detect** (2.8 standard errors, from validation, scaled to about 1,950 test days):
  - Similar models (e.g. calibrated EWMA vs RiskMetrics): an FZ0 difference of 0.010 at 1 day, α = 2.5%, roughly a **9% scale error**. At α = 1% it is 0.020 (12%). At 10 days, 0.026 (15%) and 0.047 (20%).
  - Very different models (historical simulation vs calibrated EWMA): 0.073 at 1 day (about a 27% scale error). At 10 days the required difference exceeds anything observed.

**Size and power of the tests** (`results/p1_test_size.csv`; full table in PROTOCOL §6):
- **Every test rejects a correct model at 0.5–8% at the 5% level** (200 replications, ±1.5 points).
  - The pooled ES test's 8% was noise: with 1,000 replications the three primary pooled tests run at 3.6–4.3% (`results/p1_primary_size.csv`).
  - Diebold–Mariano is slightly conservative (3–3.5%).
- **McNeil–Frey is the test that sees thin tails:** it has 100% power against normal tails on t(4) data, against 38% for Acerbi–Székely and 52% for Du–Escanciano.
  - So its rejection of calibrated EWMA in 7 of 12 development market-sides is real evidence that the normal shape is too thin, not an oversized test (its size is 4%).
  - It is weak against scale errors (17%), where Acerbi–Székely and Du–Escanciano are strong (93–94%). The tests are complementary.
- **Only DQ with weekday regressors detects a Monday effect** (47% at 97.5%); breach counts can't.
- **Coverage at 97.5% is blind to tail shape**, because normal and t(4) quantiles nearly coincide there.
- **10-day tests detect scale errors when pooled (73–84%) but hardly tail shape.**

### Things I'm unsure about
1. **The simulations assume a Gaussian copula** (pairs at 0.9) and t(5) marginals. Real joint tails may cluster more, which would make the pooled tests somewhat over-sized. Session 1 found joint tails close to Gaussian for the correlated pairs, so I expect this to be small.
2. **The "scale error" translation of the MDEs assumes a pure scale error under t(5) losses.** Real model differences are not pure scale errors; treat it as a rough guide.
3. **The selection rule's complexity order is a judgement.** It is fixed now, before any candidate exists, which is what matters.

### Next: Phase 2 (scale models, 1-day and 10-day)
1. Port GARCH and HAR, the walk-forward and the calibration from the previous repo, with their tests.
2. Add weekday factors (point-in-time, shrunk), filtered implied vol with an EWMA fallback, and multi-step term structures for 10 days.
3. Judge them on the validation window by QLIKE at 1 and 10 days, by normal-VaR breach rates by weekday and vol state, and by FZ0 with a normal shape. Shapes come in Phase 3.

---

## Session 1 (2026-10-24): setup, re-verification, tail exploration, proposed plan

**Status: approved by Oliver as proposed (start of session 2).**

### Done
- **Repo and data guard.** `git init`; `.gitignore` excludes `data/` and every data-file format; `scripts/hooks/pre-commit` (adapted from energy-vol-targeting) blocks anything under a `data/` folder, data-file extensions, notebooks, CSVs outside `results/`, results files long enough to be a daily series, and files over 2 MB. A new `scripts/hooks/commit-msg` rejects AI attribution lines. Each rule was tested by trying to commit a violating file (the workbook, a parquet, a notebook, stray and nested CSVs, a 500-row results table, a file under `etr/data/`, a 3 MB file, a message with a `Co-Authored-By` trailer): all were blocked. **A fresh clone must run `git config core.hooksPath scripts/hooks`.**
- **Read the previous repo:** README, findings brief, lock-box protocol and results, Phase 1 review, project log, and the code to be reused.
- **Ported the data pipeline** into `etr/` (`markets.py`, `expiry.py`, `returns.py`), credited in docstrings, with its tests (44 pass, including real-data roll checks). The rebuilt returns are **identical, row for row, to the previous project's** `returns.parquet`.
- **Fixed a latent loader bug:** implied vol is missing about one day a month (option expiry) and those dates have no workbook row at all, so the old `implied_vol()` forward-fill never reached them. The previous project re-filled after reindexing, so its results were not affected. Test added.
- **Re-verification** (`scripts/p0_reverify.py`, `results/p0_reverify_*.csv`) and **tail exploration on 2011–18 only** (`scripts/p0_tails.py`, `results/p0_tails_*.csv`, `results/p0_tail_curves.png`).

### Re-verification: the inherited findings this project relies on
All recomputed with independent code, not the old backtester.

| Finding | Published | Reproduced |
|---|---|---|
| Open-interest jump on the rule's switch day | TTF 152/156, NBP 195/201, HH 201/201, Brent 202/202, EUA 66/67 | identical |
| TTF drift, adjusted vs naive | −10.7% vs +10.7%/yr | −10.70% vs +10.67% |
| HH vol overstated by naive returns | 52% vs 60% | 52.4% vs 60.5% (+15.4%) |
| EUA excess kurtosis, top-1% variance share (2010–18) | 18.5, 27% | 18.5, 27.3% |
| GJR asymmetry γ (2012–18 fit) | gas ≈ −0.03, oil ≈ +0.07 | TTF −0.026, NBP −0.030, HH −0.035, Brent +0.059, WTI +0.068 |
| Weekly 99% VaR breaches, EWMA-sized trend sleeves 2011–18 | 1.2–2.2% | 1.2–1.9% (each market within one breach) |
| 2019–26 without vol targeting, TTF/NBP | z_sd 3.2–3.3, 99% breaches 17% | 3.19–3.28, 16.5–16.8% |
| 2019–26 calibrated EWMA | z_sd 0.95–1.07, 99% breaches 0.7–2.2% | identical to 3 d.p. |

2019–26 was touched only to reproduce these already-published rows.

**One inherited number needs a caveat.** The 5-day variance ratios "0.80–0.98" were computed from non-overlapping 5-day sums, which carry a standard error of about ±0.1. With overlapping sums I get 0.87–1.08. The broader claim built on them, that √time scaling overstates multi-day risk, does not survive in the form a VaR engine needs (finding 4 below).

### Tail exploration (development data only: 2011–18, TTF 2014–18)
Daily returns are standardised by the volatility forecast known the evening before: z = r / (calibrated EWMA vol). If the scale were perfect, z would have unit variance, so z isolates the **shape** problem from the **scale** problem. Its standard deviation is 1.01–1.02 in every market, so the point-in-time calibration works at the daily horizon. Before calibration, EWMA under-forecasts daily variance by 9–16% over 2011–18; the point-in-time scales applied were 1.07–1.12.

1. **The 99% tail problem is real, moderate, and asymmetric, and the asymmetry differs by market.** Gaussian 99% VaR breach rates per tail (nominal 1%):

   | | TTF | NBP | HH | Brent | WTI | EUA |
   |---|---|---|---|---|---|---|
   | falls (long position loses) | 1.6% | 0.9% | 1.4% | **2.2%** | **2.1%** | 1.7% |
   | rises (short position loses) | 1.6% | **1.8%** | 1.4% | 1.1% | 0.7% | 1.4% |

   - At 95%, Gaussian VaR is fine everywhere (3.9–5.7%).
   - Oil's left tail is heavy: its empirical 99% quantile is 2.96–3.00 sds against the normal's 2.33, so long-oil 99% VaR needs to be about 27% larger. Oil's right tail is, if anything, thinner than normal.
   - The previous project's tail numbers mixed the two tails through trend positions (mostly short gas, long or short oil). **A risk engine has to be judged on both tails separately.**
2. **Vol scaling removes some fat-tailedness, not all.** Excess kurtosis, raw → standardised: HH 3.1 → 0.8 (HH's tails are almost all vol clustering); TTF 3.0 → 2.9, NBP 2.9 → 2.7, Brent 3.2 → 2.3, WTI 2.9 → 2.4, EUA 17.3 → 4.3.
3. **Per market and tail, the tail index cannot be pinned down.** Peaks-over-threshold on the top 5% of each tail gives GPD ξ between −0.12 and 0.24, each with a standard error of about 0.1 (65–104 exceedances). The estimates are indistinguishable from each other and mostly from zero. **Market-by-market extreme-value tails would mostly fit noise; the shape has to be pooled across markets** (scale-free residuals make that legitimate), with only the asymmetry allowed to differ.
4. **10-day horizon: the error comes from volatility mean-reverting, not returns.**
   - Raw returns do mean-revert in HH and oil (lag-1 autocorrelation −0.08 to −0.10; 10-day variance ratio 0.90–1.02, SE ≈ 0.11). But that comes from the high-vol periods.
   - After vol scaling, the 10-day variance ratio is 1.00–1.18 (SE 0.07–0.10): no significant mean reversion anywhere, and positive autocorrelation in TTF, NBP and EUA.
   - √10 × calibrated EWMA **understates** 10-day risk on average (sd of z10 1.02–1.16).
   - Split by vol state (terciles of EWMA vol relative to its past year): in the calmest third it understates (sd 1.02–1.19); in the most turbulent third it is about right or overstated (0.90–1.04). That is volatility mean-reverting within the horizon, which a flat EWMA forecast ignores.
   - **Implication:** 10-day VaR needs a volatility term structure (GARCH/HAR multi-step, or a direct 10-day scale), not a return-autocorrelation haircut.
5. **Calendar time matters at the daily horizon.**
   - On scheduled report and weather days, standardised variance is 1.39× and two-sided 99% breaches are 3.2% (1.7% on other days).
   - **European gas Mondays** (weekend weather updates) are the largest effect: 4.7–5.2% breaches, variance 1.56–1.65×. It is present in both halves of the period but weakening (NBP 1.84 → 1.27).
   - Oil Wednesdays (EIA report) run at 1.16–1.35 in both halves. HH Thursdays (EIA storage) fell from 1.52 to 1.12. Oil Thursdays appear only in 2011–14.
   - The previous project found calendar inputs useless, but at a weekly horizon, where every week contains each weekday once. **For a daily engine, weekday factors are a likely gain**, estimated point-in-time and shrunk, because they drift.
6. **State dependence of the shape is weak in this sample.**
   - Breaches are a little more frequent when vol is low relative to its past year (2.2% vs 1.8% in the high-vol tercile, p = 0.12). That "calm before the storm" pattern is what an early-warning model would exploit, but it isn't established here.
   - Holding M2 vs M1 makes no difference. Gas winter vs summer: 2.1% vs 1.5%.
7. **Joint tails.**
   - TTF–NBP and Brent–WTI crash together about as often as a Gaussian copula with their correlation (0.92) implies (1.0–1.3×).
   - Cross-commodity pairs show 0.6–2.9× the Gaussian rate, but on 1–6 days each: not estimable.
   - So portfolio dependence should come from the data non-parametrically (resampling same-day residual vectors), not from a parametric copula this sample can't calibrate.
8. **"Vol doubles within a month" is rare.**
   - Defined as next-21-day realised vol ≥ 2 × today's calibrated EWMA vol: 0.8% (Brent) to 4.7% (EUA) of days, in only **3–9 episodes per market** over 2011–18.
   - Several episodes are shared (TTF and NBP on 2014-01-31 and 2016-03-30). Brier scores and calibration plots over ~20 independent episodes are almost uninformative.
   - At 1.5×, the base rate is 6–12% of days.
9. **Implied vol is a better scale for tails, once bad prints are removed.**
   - One HH print of 1.2% (26 Nov 2013, against 31% the day before) produced a 10-σ standardised move.
   - With a point-in-time plausibility filter (implied vol within 1/3–3× EWMA), implied-vol-scaled residuals have lower kurtosis than EWMA-scaled ones in all three markets: HH 0.5 vs 0.8, Brent 1.9 vs 2.3, WTI 1.5 vs 2.4.
   - Its level needs shrinking by 10–27% in variance terms (the variance risk premium).
10. **Power.** Kupiec test at 99%, chance of detecting a true breach rate of 1.5× / 2× nominal:

    | Sample | 1.5× | 2× |
    |---|---|---|
    | one market, 4 years daily | 34% | 78% |
    | one market, 8 years daily | 52% | 96% |
    | 4.5 effective markets pooled, 8 years | 99% | 100% |
    | one market, 10-day non-overlapping, 8 years | 13% | 23% |

    **Per-market 10-day breach tests are essentially powerless.**

### Where I'd change the framing
1. **Evaluate both tails: long and short unit positions, not one direction.** The asymmetry is market-specific (oil left-heavy, NBP right-heavy), and a desk holds both.
2. **"Volatility forecasting is solved" holds at the weekly horizon, not the daily one.** Calendar-time effects and implied vol as a tail scale are first-order for daily VaR. The engine should be **scale × shape**, and both parts get evaluated.
3. **Drop "√time overstates multi-day risk".** For vol-scaled VaR it understates in calm states and overstates in turbulent ones. The 10-day model needs a vol term structure.
4. **10-day VaR can't be validated market by market.** Evaluate it pooled across markets, with overlap-robust inference (HAC, block bootstrap) and the joint VaR–ES score. Say in advance that a null 10-day result is uninformative.
5. **Pool the tail shape across markets** (finding 3); per-market EVT is mostly noise.
6. **Early-warning: use 1.5× as the main event and report 2×.** Benchmark it against a vol-state logistic, not just the base rate, because vol mean reversion alone makes "doubling" likelier from calm states. Feed it into VaR only if it passes a pre-set rule on validation data.
7. **Portfolio dependence:** joint filtered historical simulation, plus the desk-standard univariate model on the portfolio's own P&L history as a baseline.

### Holdout design (proposal)
| Option | Clean? | Power | Verdict |
|---|---|---|---|
| New markets from a fresh pull (gasoil, ULSD, RBOB; coal/power if available) | Fully | Moderate: products correlate about 0.8–0.9 with crude, so they add perhaps 1–1.5 effective markets | Best confirmation, if the pull happens |
| Forward data after Oct 2026 | Fully | Very low: about 1 expected 99% breach per market per 100 days | Descriptive live track record only |
| 2019–26 on the six markets | Partly: examined for weekly vol levels and weekly trend-sleeve VaR, **not** for daily tails, ES, 10-day risk, joint tails or stress probabilities | High: pooled about 90 expected daily 99% breaches; covers COVID, negative WTI and the 2021–23 gas crisis | Main test, labelled semi-blind |
| Pre-2010 history (fresh pull from 2005) | Fully | Low for testing: models need 5+ years of burn-in | Better as extra training history (2008) |

**Recommendation:**
- **Seal 2019-01-01 onwards now for all tail work.** This session's exploration stopped at 2018. The final evaluation runs once on 2019-01-01 → end of data, under a protocol registered before any tail model is built.
- Results for the six markets are labelled **semi-blind**. Any new markets from a fresh pull are run through the frozen engine as a **blind replication**; their roll schedules are verified with open interest only, without looking at returns' tails.
- Data after Oct 2026 is appended as a **descriptive live check**.
- Development keeps the previous split: expanding-window annual refits from 2010, model selection on **2015–18**, and 2012–14 as an earlier check (GARCH needs about 5 years, so earlier refits are weak).

---

## Plan (approved by Oliver, 2026-10-24)

### Layout (a handful of modules)
```
etr/        markets.py, expiry.py, returns.py   (done: data in, returns out)
            scale.py      vol forecasts: EWMA (+ weekday factors), GJR-GARCH, HAR, implied vol
                          with filter and fallback; 1-day and 10-day; walk-forward and calibration
            tails.py      shape models on standardised residuals: normal, t, skewed-t, filtered HS,
                          pooled peaks-over-threshold; scale x shape -> VaR/ES; multi-day
            learned.py    scale-free learned VaR/ES model and the stress early-warning
            backtest.py   coverage, independence, DQ, traffic light, ES tests, joint VaR-ES score,
                          Diebold-Mariano, model confidence set, Holm, overlap-robust inference
            portfolio.py  portfolio P&L and joint filtered historical simulation
scripts/    build_data.py, p<phase>_*.py, run_holdout.py
tests/      synthetic-data, look-ahead and mutation tests; real-data tests skip without the workbook
results/    p<phase>_*.csv and *.png (summary tables and charts only)
PROTOCOL.md (the pre-registration), PROJECT_LOG.md, README.md
```

### Phases (one per session; each ends with tests passing, a log entry and commits)

**Phase 1: the yardstick, then pre-registration.** Build the evaluation before any model, so the tests can't be bent to fit a favourite.
- `backtest.py`:
  - Kupiec;
  - Christoffersen (independence and conditional coverage);
  - Engle–Manganelli dynamic-quantile test, with weekday and vol-state regressors (it catches the Monday effect, which breach counts can't);
  - Basel traffic light per 250 days;
  - ES backtests: Acerbi–Székely Z2 (simulated under each model's own forecast distribution) and McNeil–Frey;
  - the FZ0 joint VaR–ES loss (Patton, Ziegel & Chen 2019): the zero-homogeneous member of the Fissler–Ziegel family, scale-free like QLIKE, so markets and regimes can be pooled;
  - Diebold–Mariano with HAC, model confidence set, Holm;
  - overlapping 10-day handling.
- **Two baselines a desk would recognise:** historical simulation (500 days) and RiskMetrics (EWMA-normal).
- **Verified by simulation:** each test rejects at about its nominal rate when the model is right, and rejects reliably when it is wrong. FZ0 is minimised by the true VaR/ES. Mutation tests (shift the forecast by a day, use σ_t instead of σ_{t−1}) must fail a test.
- **Then write and commit `PROTOCOL.md` before any tail model exists.** It fixes the test window, markets, positions and portfolios, horizons and levels (VaR 95/97.5/99%, ES 97.5%), the primary and secondary tests, decision rules, multiple-testing corrections, minimum detectable effects (simulated), the candidate model families, and the rule that will pick among them on 2015–18.

**Phase 2: scale models, 1-day and 10-day.**
- Port GARCH, HAR, walk-forward and calibration from the previous repo.
- Add weekday factors (point-in-time, shrunk), implied vol with the plausibility filter and an EWMA fallback, and multi-step term structures.
- Judged by QLIKE at 1 and 10 days, and by Gaussian-VaR breach rates by weekday and vol state.
- *Verified by:* parameter recovery, look-ahead perturbation, purge tests, and synthetic weekday effects recovered.

**Phase 3: tail (shape) models and the 1-day engine.**
- Candidates, all on the best one or two scales:
  - normal, Student-t and Hansen skewed-t (pooled, with per-market asymmetry);
  - filtered historical simulation (pooled and per market);
  - peaks-over-threshold GPD per tail with a pooled tail index (McNeil–Frey).
- Full backtests on 2015–18 for long and short positions; selection by the registered rule.
- *Verified by:* synthetic data with known skewed fat tails, where each estimator must recover the true quantile and ES; GPD must recover ξ.

**Phase 4: 10-day horizon.**
- Compare three approaches:
  - √10 × the 1-day model;
  - multi-step simulation (vol term structure plus filtered-HS paths);
  - a direct 10-day scale with a pooled empirical distribution of 10-day residuals.
- Rolls inside the horizon come for free from contract-consistent returns; holiday gaps are handled through spans.
- Pooled, overlap-robust backtests and the FZ0 score.

**Phase 5: portfolio.**
- Registered portfolios: an equal-risk long basket, a short basket, TTF–NBP and Brent–WTI spreads, a gas-vs-oil book, and a fixed-seed set of random long/short books.
- Methods: univariate engine on the portfolio's own P&L history (the desk standard), joint filtered HS, and an EWMA-covariance Gaussian/t baseline.
- P&L as a percentage of gross notional, FX-neutral (as before).

**Phase 6: learned model and stress early-warning.**
- (a) A linear model whose VaR and ES are multiples of the scale, depending on scale-free inputs (vol state, weekday, implied/realised ratio, trend strength, curve slope), fitted by minimising FZ0.
- (b) A small network with the same inputs and loss, only if (a) shows the inputs carry information. I'll explain every choice as it's made.
- Early warning: a pooled logistic model for P(vol ≥ 1.5× / 2× within 21 days), judged by Brier skill against a vol-state baseline and by reliability, with block bootstrap. It feeds VaR only if it passes the registered rule.

**Phase 7: freeze, holdout, write-up.**
- Freeze the selected configuration (commit), then commit the holdout script unrun. Run it once on 2019→ (plus new markets if pulled) and report everything, labelled.
- Robustness checks and a README write-up.

**Cross-cutting checks:**
- every timing-sensitive function gets a look-ahead perturbation test;
- every estimator and test is checked on synthetic data with a known answer;
- seed stability for anything simulated;
- the attribution check before every push.

### Open questions for Oliver
1. **Holdout:** do you approve "seal 2019→ now, semi-blind main test, new markets as blind replication, forward data descriptive"? Can you get terminal time for the fresh pull (see the previous repo's `handover/data_checklist.md`)? Constant-maturity implied vol for all six markets would also fix the front-month implied-vol weaknesses found here.
2. **Both tails:** OK to evaluate long and short positions separately?
3. **Early-warning event:** 1.5× as the main definition, 2× reported?
4. **Portfolios:** are the proposed books the ones that matter for the roles you're targeting, or do you have a desk-style book in mind?
5. **Levels:** VaR 95 / 97.5 / 99% and ES 97.5% (the Basel FRTB pairing), with the traffic light at 99%?

### Things I'm unsure about
1. **Weekday effects drift** (NBP Monday 1.84 → 1.27; oil Thursday vanished). They may not survive out of sample; Phase 2 must show they do on 2015–18 before they enter the engine.
2. **The implied-vol filter band (1/3–3×) is my choice,** made after seeing one bad print. It's a data-cleaning rule, so I think that's acceptable, but it's fixed now and won't be tuned further.
3. **Joint-tail and early-warning conclusions rest on handfuls of events.** They're hypotheses, not findings.
4. **The GPD standard errors are asymptotic,** and rough at about 100 exceedances.
5. **2019–26 is only semi-blind.** General lessons from it (the 2021–23 gas regime, the scale-free design) already shape choices here. The protocol will say so.

### Next
Wait for Oliver's approval of the framing, the holdout design and the phases. Then Phase 1: `etr/backtest.py` with simulation-verified tests, then `PROTOCOL.md`, committed before any tail model is built.
