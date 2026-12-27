# Phase 6b: time to next breakdown

> **SIMULATED DATA** (seed 42, folds F1 to F4). These are not results from a real factory. The final test has not been run and its seeds have not been generated.

Rules, candidates and limits: `protocol/survival_v1.yaml` (sha256 `f0bd033f200740e2`), committed before any result here was computed. Protocol sha256 `7d5134bdae337296`. Written by `survival/report.py`.

"Time to next breakdown" is the number of days from a forecast date to the next **recorded** breakdown. It is not remaining useful life: these machines are repaired and keep running.

## Answer

**Neither Cox nor the Random Survival Forest adds anything over the curve the selected model already gives.** The app should use the shrunk-rate curve.

| Question | Result |
|---|---|
| Does any model beat the shrunk-rate curve? (IBS more than 0.001 lower, interval below 0) | **No.** All three others are worse, and every interval lies above 0 |
| May the app show the curve, days 0 to 30? (forecast within 2 points of the observed share on every day) | **Yes.** Largest gap 0.8 points, on day 25 |
| May the app show a median? (within 5 points overall and 10 points in every group large enough to judge) | **Yes,** where it falls within 30 days: 83% of machine-weeks. Medians of 10 days or less were too rare to check |
| Are hazard ratios constant over the 30 days? | **No** for the planned working days, but it makes no practical difference |

- The better of the two survival models is Cox, ridge penalty. Its IBS is 0.2004 against 0.1990 for the shrunk rate: +0.0013 (+0.0007 to +0.0020).
- The shrunk rate also ranks machines at least as well: C-index 0.581 among machines of the same week, against 0.575.
- **All C-indices are low.** 0.5 is a coin toss. Past breakdowns say something about which machine fails next, but not much.
- **This was expected.** Phase 6a had already shown the shrunk rate ahead of logistic regression and Random Forest on the same rows, so the rule was not written blind.

## Main comparison

`factory_like` with `breakdown_only`, recorded labels, calibrated: 8,495 machine-weeks, 5,229 with a recorded breakdown within 30 days.

| Model | IBS | Minus the shrunk rate (95% interval) | C-index, all pairs | C-index, same week | Minus the shrunk rate, same week |
| --- | --- | --- | --- | --- | --- |
| Kaplan-Meier by machine type | 0.2045 | +0.0055 (+0.0037 to +0.0073) | 0.542 (0.526 to 0.557) | 0.542 | -0.040 (-0.053 to -0.028) |
| **Shrunk past rate** | 0.1990 | reference | 0.583 (0.568 to 0.596) | 0.581 |  |
| Cox, ridge penalty | 0.2004 | +0.0013 (+0.0007 to +0.0020) | 0.579 (0.564 to 0.592) | 0.575 | -0.007 (-0.012 to -0.002) |
| Random Survival Forest | 0.2014 | +0.0023 (+0.0013 to +0.0033) | 0.573 (0.558 to 0.588) | 0.572 | -0.010 (-0.016 to -0.004) |
| Cox, one model per stage (diagnostic) | 0.2004 | +0.0013 (+0.0006 to +0.0020) | 0.577 (0.562 to 0.591) | 0.574 | -0.008 (-0.012 to -0.003) |

- **IBS** (integrated Brier score) is the average squared error of the curve over days 1 to 30. Lower is better.
- **C-index** is the share of pairs in which the machine with the higher forecast risk breaks down first. The same-week version is the choice a maintenance team makes.
- Intervals come from 2,000 draws of whole machines. Models are not refitted, so the intervals are a little too narrow.

![Forecast and observed curves](figure1_forecast_and_observed.png)

*Figure 1. SIMULATED. Machine-weeks in four equal groups by each model's own 30-day risk. Flat parts are Sundays, when the factory is closed. Kaplan-Meier has only one curve per machine type and fold, so its groups cut through ties and their order means little.*

| Fold | Kaplan-Meier by machine type | Shrunk past rate | Cox, ridge penalty | Random Survival Forest |
|---|---|---|---|---|
| F1 | 0.2055 | 0.2006 | 0.2029 | 0.2025 |
| F2 | 0.2037 | 0.2001 | 0.2007 | 0.2023 |
| F3 | 0.2062 | 0.2010 | 0.2018 | 0.2026 |
| F4 | 0.2027 | 0.1946 | 0.1961 | 0.1981 |

### Does the answer hold elsewhere?

- **Without calibration:** the shrunk rate still has the lowest IBS (0.1999; Cox 0.2010, Random Survival Forest 0.2015).
- **Without windows that contain a factory closure:** the same (0.2009; 0.2023 and 0.2030).
- **Other records and more features** (difference from the shrunk rate in brackets):

| Records | Features | Kaplan-Meier by machine type | Shrunk past rate | Cox, ridge penalty | Random Survival Forest |
| --- | --- | --- | --- | --- | --- |
| `complete` | `breakdown_only` | 0.2070 (+0.0063) | 0.2006 | 0.2016 (+0.0009) | 0.2029 (+0.0023) |
| `typical` | `breakdown_only` | 0.2042 (+0.0058) | 0.1984 | 0.1992 (+0.0008) | 0.2006 (+0.0022) |
| `poor` | `breakdown_only` | 0.1936 (+0.0058) | 0.1878 | 0.1884 (+0.0007) | 0.1892 (+0.0015) |
| `complete` | `full` | 0.2070 (+0.0063) | 0.2006 | 0.2017 (+0.0011) | 0.2033 (+0.0026) |
| `typical` | `full` | 0.2042 (+0.0058) | 0.1984 | 0.1993 (+0.0009) | 0.2005 (+0.0021) |
| `poor` | `full` | 0.1936 (+0.0058) | 0.1878 | 0.1886 (+0.0008) | 0.1896 (+0.0018) |

No model passes the rule in any of these cells. No other model has a lower IBS anywhere, not even with the extra records in `full`.

- **A stronger Cox penalty** (added after the results as a check, not a new candidate). Cox chose the strongest penalty in the grid, 1,000, in 4 of 4 folds, so an even stronger one might have done better. It does not change the answer: penalty 10,000: +0.0019 (+0.0012 to +0.0026); penalty 100,000: +0.0028 (+0.0018 to +0.0036). Both are worse than the penalty that was chosen.

## Proportional hazards

Cox assumes that a feature changes the risk by the same factor on every day. The test is run per feature and fold, clustered by machine and Holm-adjusted.

| Feature | Folds that fail | Direction |
| --- | --- | --- |
| planned working days, next 7 days | 4 of 4 | effect shrinks with the days ahead |
| planned working days, next 14 days | 4 of 4 | effect shrinks with the days ahead |

- **This failure was expected.** A closure in the first week removes all risk in that week and says little about week four. A constant factor cannot express that.
- **The overall risk score passes** in all folds (smallest p before adjustment 0.358).
- **It makes no practical difference.** Three separate Cox models, one per stage, change the IBS by -0.00001 (-0.00034 to +0.00030). The limit for "matters" was 0.001. This version would not beat the shrunk rate either.

## What the app may show

![App curves](figure2_app_curves.png)

*Figure 2. SIMULATED. Machines with the highest, upper-quartile, median and lowest 30-day risk in the week of 2025-05-26. The median of the highest-risk machine is in the range that could not be checked.*

**The curve, days 0 to 30.** It passes exactly through the 7, 14 and 30-day risks, so the app cannot contradict itself. Between them, the risk is spread over the planned working days. On average, the forecast is within 0.8 points of the observed share on every day.

**The median,** the day by which about half of the machines with this record have a recorded breakdown:

| Predicted median | Machine-weeks | Machines | Forecast share by that day | Observed share | Result |
| --- | --- | --- | --- | --- | --- |
| **all within 30 days** | 7,047 | 257 | 51.0% | 51.6% | Pass |
| day 1-10 | 28 | 2 | 52.2% | 42.9% | too few to judge |
| day 11-15 | 685 | 46 | 51.3% | 51.4% | Pass |
| day 16-20 | 3,150 | 175 | 51.1% | 51.9% | Pass |
| day 21-25 | 1,920 | 195 | 50.9% | 52.8% | Pass |
| day 26-30 | 1,264 | 157 | 50.8% | 49.4% | Pass |
| more than 30 days (share by day 30) | 1,448 | 125 | 44.4% | 46.1% |  |

**Medians of 10 days or less are not confirmed:** they come from 2 machines and 28 machine-weeks, with 43% observed against 52% forecast. The committed rule still allows them, because groups this small are not judged.

Rules for the app:

- Say "about half of machines with this record have a breakdown recorded within N days". **It is not a date to plan around:** the other half run longer.
- Where the 30-day risk is below 50%, say "more than 30 days". Never draw or quote anything beyond day 30.
- Say "recorded breakdown". The curve is too optimistic when breakdowns go unlogged (next section).
- **Forecast on Mondays, or check first.** Every forecast date here is a Monday. The shrunk-rate curve uses the planned calendar, so it should carry over to other weekdays, but that has not been tested.
- The app needs the factory's planned closure dates. Without them, `breakdown_only_nocal` applies, and its curve was not studied here.

## Unlogged breakdowns

On true labels, the curve is too optimistic. The Phase 7a correction, `S(t)^(1/c)` with c from a 4-week audit, repairs most of it. Forecast minus true share with a breakdown:

| Records | Curve | Day 7 | Day 14 | Day 21 | Day 30 |
| --- | --- | --- | --- | --- | --- |
| `factory_like` | no correction | -0.023 | -0.036 | -0.043 | -0.044 |
| `factory_like` | corrected | -0.004 | -0.006 | -0.008 | -0.006 |
| `complete` | no correction | -0.004 | -0.005 | -0.009 | -0.008 |
| `complete` | corrected | -0.004 | -0.005 | -0.009 | -0.008 |
| `typical` | no correction | -0.021 | -0.032 | -0.041 | -0.041 |
| `typical` | corrected | -0.002 | -0.003 | -0.006 | -0.005 |
| `poor` | no correction | -0.059 | -0.095 | -0.117 | -0.125 |
| `poor` | corrected | -0.005 | -0.009 | -0.013 | -0.013 |

- For `factory_like`, the correction changes the IBS on true labels by -0.0012 (-0.0019 to -0.0004). It lowers the IBS for `factory_like`, `typical`, `poor`.
- The model ranking is the same on true labels: shrunk rate 0.2028, Cox 0.2041, Random Survival Forest 0.2052, Kaplan-Meier 0.2083.
- `complete` misses nothing, so its audit gives c = 1 and nothing changes.
- This is a best case: the simulator misses breakdowns at random. Only correct with c from an audit.

## From one breakdown to the next, by machine type

**Descriptive only.** Not used for selection, tuning or the app's forecasts. `factory_like` records, events before 2025-07-01.

| Machine type | Machines | Gaps | Censored | Median gap (95% interval) | Still running after 30 days | after 90 days | after 180 days |
| --- | --- | --- | --- | --- | --- | --- | --- |
| flatlock | 48 | 930 | 48 (5.2%) | 19 days (16 to 21) | 32% | 3.8% | 0.2% |
| lockstitch | 138 | 2,038 | 138 (6.8%) | 28 days (26 to 30) | 47% | 10.6% | 1.4% |
| other | 32 | 579 | 32 (5.5%) | 23 days (19 to 28) | 39% | 5.4% | 1.4% |
| overlock | 82 | 1,910 | 82 (4.3%) | 19 days (17 to 21) | 32% | 3.9% | 0.3% |
| all types | 300 | 5,457 | 300 (5.5%) | 22 days (21 to 24) | 38% | 6.5% | 0.8% |

![Gaps by machine type](figure3_gaps_by_type.png)

*Figure 3. SIMULATED. Kaplan-Meier curves of the gap from one recorded breakdown to the next, up to 180 days.*

- **Unlogged breakdowns make the gaps look longer.** Two real gaps with a missing entry between them read as one long gap.
- **Censored:** 300 of 5,457 gaps. Each machine's last gap ends without a breakdown, at its record end or on 2025-06-30, whichever is earlier.
- **Left out:** the time before a machine's first recorded breakdown, because nobody knows when that gap began. Every machine has at least one recorded breakdown.
- Machines that break down often contribute more gaps. The curve describes gaps, not machines, and looks shorter than the experience of a typical machine.
- Intervals come from draws of whole machines, because one machine has many gaps.
- Gaps are in calendar days, start to start, Sundays and closures included.

## Limits

- **Censoring was not really tested.** Every row used has at least 30 days of follow-up, so nothing is censored before day 30. Up to there, Kaplan-Meier is a simple share. Real factory records with short histories will need the censoring.
- **30 days is the longest supported horizon.** Each three-month block has about 9 weekly dates with 30 days of follow-up, but only 4 or 5 with 60.
- **One simulated factory.** The simulator gives each machine a lasting hidden quality and a rate per type, which is close to what the shrunk rate assumes. This data may favour it.
- Weekly windows overlap, so the number of machines, not rows, is the real sample size.
- These folds were also used to choose the model in Phase 6a.
- scikit-survival 0.26.0 was installed without `ecos`, `osqp` and `numexpr`, which only its unused SVM code needs. No pinned version changed. Its licence is GPL-3, so it should not become a backend dependency without a decision. The shrunk-rate curve does not need it.
- To keep the forest fast, its numeric features are grouped into at most 64 levels, as declared.
- Files: `numbers.csv` (every number), `results.json`, `manifest.json` (hashes and package versions), and the figures as PNG and PDF.
