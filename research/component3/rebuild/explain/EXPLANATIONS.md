# Phase 7b: what drives each forecast

> **SIMULATED DATA** (seed 42, folds F1 to F4). These are not results from a real factory. The final test has not been run and its seeds have not been generated.

Rules and limits: `protocol/explanations_v1.yaml` (sha256 `20f5b382ffd1d704`), committed before any explanation was computed. Protocol sha256 `7d5134bdae337296`. Written by `explain/report.py`. Records `factory_like`, features `breakdown_only`.

A **risk driver** is what moves the model's forecast. It is not the reason a machine breaks down.

## Results against the declared limits

| Check | Result |
|---|---|
| 1. Contributions add up to the calibrated forecast (within 1e-9) | **Pass.** Largest error 1e-16 in 25,485 forecasts |
| 2. The three models agree on the largest group | **Pass:** own record, on weeks without a closure. **With closure weeks they would not agree** (see part 2) |
| 2. Contributions and permutation importance agree | **Pass** for all three models |
| 2. Own record stays above type in all 4 folds | **Pass** for all three models |
| 2. The same for resampled machines and refitted models (at least 95%) | **Pass.** The lowest share is 100% |
| 2. The named driver survives a refit (at least 90%) | **Pass.** 95.7% at the lowest horizon, but only 90.4% in fold F3 |
| 3. Own record follows hidden quality and true risk (interval above 60%) | **Pass** overall. **Weak or absent with short records** |
| 4. Every sentence agrees with the numbers | **Pass** for all 25,485 sentences |

**In short:** the machine's own record is the main driver in all three models. The explanation can be trusted most for machines with more than a year of records. With 90 days or less, it says little about a machine's true 7 and 14-day risk.

![Explanations](figure1_explanations.png)

*Figure 1. SIMULATED. A: contributions for five machines chosen by rule. B: importance of each group, weeks without a closure, mean of the three stages. C: how often the own-record contribution puts two machines of the same type and week in the right order, with 95% intervals.*

## 1. The selected model, explained exactly

The forecast is split over three groups with exact Shapley values, using all 8 combinations. The machine is compared with an **average machine in a normal week**: average type, 6, 12 and 26 planned working days, and as many breakdowns as average for the same days observed.

- **Forecast = average machine + type + own record + planned working days.**
- The split follows the model's own weights. The own record counts for days / (days + k), the type for the rest. A machine without records gets exactly 0 from "own record", an unknown type exactly 0 from "type".
- **The choice of average machine changes the split, not the forecast.** Comparing with an empty record would credit the type for part of what the model takes from the machine's own record.

Average size of each contribution, in points of probability, and the full range:

| Group | 7 days | 14 days | 30 days |
| --- | --- | --- | --- |
| Own record | 3.5 (-11.0 to +19.3) | 5.6 (-19.0 to +27.7) | 7.2 (-29.8 to +26.4) |
| Machine type | 1.3 (-3.8 to +3.7) | 2.1 (-6.0 to +5.5) | 2.7 (-8.1 to +6.8) |
| Planned working days | 0.6 (-32.1 to +0.0) | 1.0 (-20.8 to +0.0) | 0.9 (-10.2 to +0.0) |

**The average machine is not the middle machine.** Its 30-day risk is 62% to 64% depending on the fold, a little above the mean forecast. So more machine-weeks read "lower" than "higher":

| Horizon | Higher than average | About average (within 2 points) | Lower than average |
| --- | --- | --- | --- |
| 7 days | 32% | 29% | 40% |
| 14 days | 36% | 19% | 45% |
| 30 days | 37% | 16% | 47% |

## 2. Comparison with logistic regression and XGBoost

SHAP values add up on log-odds, for days 1-7, 8-14 and 15-30 separately. They cannot be added up into p14 or p30, so all three models are compared on that scale, against the average training week. Weeks without a closure:

| Model | Stage | Own record | Machine type | Planned working days | Same order in |
| --- | --- | --- | --- | --- | --- |
| Shrunk past rate (selected) | days 1-7 | 0.221 | 0.082 | 0.037 | 4 of 4 folds, 100% of draws, 100% of refits |
| Shrunk past rate (selected) | days 8-14 | 0.227 | 0.084 | 0.038 | 4 of 4 folds, 100% of draws, 100% of refits |
| Shrunk past rate (selected) | days 15-30 | 0.263 | 0.097 | 0.046 | 4 of 4 folds, 100% of draws, 100% of refits |
| Logistic regression | days 1-7 | 0.193 | 0.101 | 0.067 | 4 of 4 folds, 100% of draws, 100% of refits |
| Logistic regression | days 8-14 | 0.205 | 0.098 | 0.067 | 4 of 4 folds, 100% of draws, 100% of refits |
| Logistic regression | days 15-30 | 0.262 | 0.116 | 0.054 | 4 of 4 folds, 100% of draws, 100% of refits |
| XGBoost | days 1-7 | 0.155 | 0.113 | 0.041 | 4 of 4 folds, 100% of draws, 100% of refits |
| XGBoost | days 8-14 | 0.169 | 0.119 | 0.053 | 4 of 4 folds, 100% of draws, 100% of refits |
| XGBoost | days 15-30 | 0.240 | 0.120 | 0.037 | 4 of 4 folds, 100% of draws, 100% of refits |

**The closure weeks matter for this result.** They were left out by a rule set beforehand, because a fully closed week has a risk of 0, which is minus infinity in log-odds. With them, planned working days become the largest group of the selected model for days 1-7 and days 8-14 (0.45 against 0.22 for days 1-7), but not for the other two models. In points of probability (part 1, all weeks), own record is the largest at every horizon.

Permutation importance: rise in the Brier score, times 10,000, when a group is shuffled between machine-weeks. Weeks without a closure, all weeks in brackets:

| Model | Horizon | Own record | Machine type | Planned working days |
| --- | --- | --- | --- | --- |
| Shrunk past rate (selected) | 7 days | 44.4 (41.9) | 2.8 (2.5) | 0.0 (28.7) |
| Shrunk past rate (selected) | 14 days | 106.0 (100.5) | 9.5 (8.0) | 0.0 (23.9) |
| Shrunk past rate (selected) | 30 days | 165.7 (158.3) | 21.3 (18.2) | 0.0 (14.1) |
| Logistic regression | 7 days | 34.4 (33.0) | 4.4 (3.9) | 0.0 (19.2) |
| Logistic regression | 14 days | 80.6 (78.9) | 11.6 (10.6) | 0.0 (22.4) |
| Logistic regression | 30 days | 135.5 (135.0) | 23.7 (22.0) | 0.0 (15.1) |
| XGBoost | 7 days | 23.6 (22.8) | 6.3 (5.8) | 0.0 (20.5) |
| XGBoost | 14 days | 56.4 (54.9) | 15.4 (14.0) | 0.0 (23.6) |
| XGBoost | 30 days | 101.9 (100.5) | 26.4 (24.8) | 0.0 (12.1) |

- **Planned working days cannot be ranked against the other groups.** They are the same for every machine in a week, so they move the level of all forecasts and never the order of machines. F1 has no closure weeks.
- **The models largely agree on which machines' records raise the risk.** The own-record contributions of two models have a rank correlation of 0.86 to 0.93.
- **The groups do not match exactly.** For the learned models, "own record" also holds recent counts, downtime and waiting time. The last two have an average contribution of 12% to 18% of the size of the whole group for logistic regression, and 10% to 28% for XGBoost.
- **XGBoost mixes groups a little:** 5% to 11% of its SHAP total comes from effects between groups. SHAP splits these evenly.

**After a refit.** The app will refit the model from time to time. Where a sentence names a driver, the model of the fold before names the same one for 95.7% to 96.0% of machine-weeks. F3 is the weak spot (90.4% to 90.7%): there, k doubles from 180 to 365, so every forecast leans more on the type.

## 3. Check against the hidden truth

**A real factory cannot do this check.** Two machines of the same type in the same week are compared: does the one with the higher own-record contribution also have the worse hidden quality, or the higher true risk? 50% is a coin toss. "Follows" needs a 95% interval entirely above 60%, "weakly" above 50%.

| Days observed | Machine-weeks | Machines | Hidden quality | Verdict | True 7-day risk | Verdict | True 30-day risk | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **all** | 8,495 | 279 | 73% (70% to 77%) | follows | 72% (68% to 75%) | follows | 73% (69% to 76%) | follows |
| 0-90 | 647 | 80 | 65% (55% to 73%) | follows weakly | 59% (50% to 67%) | does not follow | 60% (51% to 69%) | follows weakly |
| 91-180 | 838 | 109 | 68% (58% to 77%) | follows weakly | 59% (51% to 68%) | follows weakly | 61% (52% to 69%) | follows weakly |
| 181-365 | 1,632 | 132 | 68% (60% to 75%) | follows weakly | 66% (59% to 73%) | follows weakly | 67% (60% to 74%) | follows weakly |
| 366-730 | 3,931 | 204 | 74% (70% to 78%) | follows | 74% (70% to 77%) | follows | 75% (71% to 78%) | follows |
| over 730 | 1,447 | 109 | 78% (73% to 83%) | follows | 78% (73% to 82%) | follows | 79% (74% to 83%) | follows |

- **The explanation follows the truth better with more history.** The share of pairs in the right order rises from 65% to 78% for hidden quality.
- **With 90 days or less, the own-record contribution does not follow the true 7 or 14-day risk.** For 14 days, 59% (50% to 68%) of pairs are in the right order. This supports telling the reader when a forecast is mostly based on an average.
- **The size is about right.** One point more contribution goes with 1.00, 0.97 and 0.92 points more true risk for 7, 14 and 30 days (all three intervals include 1).
- **Partly built in.** The simulator gives every machine a lasting hidden quality, which is what the shrunk rate assumes. A pass here does not show that this works in a factory.

## 4. Plain wording for the app

One or two sentences from a fixed template (`explain/wording.py`), chosen by rule:

| Case | Horizon | Forecast (average machine) | Sentence |
| --- | --- | --- | --- |
| Highest risk | 30 days | 90% (64%) | Higher than average for the next 30 days; main risk driver: its own record, 66 recorded breakdowns in 876 days (about 26 is average). |
| Middle risk | 30 days | 63% (64%) | About average for the next 30 days, with 16 recorded breakdowns in 473 days (about 14 is average). |
| Lowest risk | 30 days | 34% (64%) | Lower than average for the next 30 days; main risk driver: its own record, 8 recorded breakdowns in 876 days (about 26 is average). |
| Shortest record | 30 days | 50% (64%) | Lower than average for the next 30 days; main risk driver: its own record, 2 recorded breakdowns in 150 days (about 4 is average). With 150 days of records, this is still mostly based on the average for its type. |
| Closure week | 7 days | 0% (22%) | Lower than average for the next 7 days; main risk driver: no planned working days in the next 7 days (6 is normal). |
| New machine | 30 days | 69% (63%) | Higher than average for the next 30 days; main risk driver: its machine type (overlock), with more breakdowns than average. There are no records yet, so this is based on the average for its type. |

- **About average** means within 2 points of the average machine. No driver is named then.
- **The driver** is the group with the largest contribution in the direction of the difference. Of the 30-day sentences that name one, 75% name the own record, 18% the type and 7% planned working days.
- **Little history** (own record weighs less than half): 2,276 of 8,495 machine-weeks. In 918 of these, the sentence names the own record as the main driver **and** says the forecast is mostly based on the average for its type. Both are true: the forecast starts from the average, and the few records explain the largest part of the difference from it. Test this wording with maintenance staff.
- **Never "because" or "cause".** The template says "risk driver" only.
- **New machine:** only 7 machine-weeks here. **Unknown type:** none here, so it was only tested on made-up cases.

## Display rules recorded for the app

In `protocol/app_display_v1.yaml`. They change no model and leave `survival_v1.yaml` as it is:

- **No median of 10 days or less.** Show the 7, 14 and 30-day risks and say there is too little evidence for a median. The curve is hidden too, because the median can be read from it.
- **Forecast dates are Mondays only.** The app uses the latest Monday, shows that date, and says that later events are not included yet.

## Limits

- **One simulated factory.** The same frozen analysis should be repeated on the reserved seeds in the final evaluation.
- **Not blind:** Phase 6b had shown that machine type alone ranks machines worse than the full model, so own record was expected to come out on top.
- **Explanations inherit the model's weakness.** The model separates machines only modestly (C-index 0.58 in Phase 6b). An exact explanation of a modest forecast is still a modest forecast.
- **Unlogged breakdowns are not visible.** "Recorded breakdowns" may be fewer than the real ones.
- Weekly windows overlap, so the number of machines, not rows, is the real sample size. Intervals resample whole machines and do not refit the model.
- `shap` 0.54.1 works with the pinned versions. For XGBoost it returns the same values as XGBoost's built-in contributions, so the two are not independent.
- Files: `numbers.csv` (every number), `results.json`, `manifest.json` (hashes and package versions), and the figure as PNG and PDF.
