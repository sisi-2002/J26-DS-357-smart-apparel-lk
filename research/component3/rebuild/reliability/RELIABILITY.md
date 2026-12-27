# Phase 7a: prediction reliability (N2)

> **SIMULATED DATA** (seed 42, folds F1 to F4). These are not results from a real factory. The final test has not been run and its seeds have not been generated.

Rules and limits: `protocol/reliability_v1.yaml` (sha256 `dbd106191c016b7e`), committed before any result here was computed. Protocol sha256 `7d5134bdae337296`. Written by `reliability/report.py`. Model: the shrunk past rate selected in Phase 6a, on `breakdown_only`. Lower Brier is better.

## Results against the declared limits

| Part | What was tested | Records | Result |
| --- | --- | --- | --- |
| A | Ranges with the first k (tuned for the forecast score) | complete, no correction | **Fail** |
| A | Ranges with the first k (tuned for the forecast score) | factory_like, exact c | **Fail** |
| A | Ranges with the first k (tuned for the forecast score) | factory_like, 4-week audit c | **Fail** |
| A | Ranges with the second k (chosen by likelihood) | complete, no correction | **Fail** |
| A | Ranges with the second k (chosen by likelihood) | factory_like, exact c | **Fail** |
| A | Ranges with the second k (chosen by likelihood) | factory_like, 4-week audit c | **Fail** |
| B | Evidence changes how far the forecast can be trusted | factory_like, 6 tests | 6 × no material effect |
| C | Correction with c from a 4-week audit | typical | Pass |
| C | Correction with c from a 4-week audit | poor | Pass |
| C | Correction with c from a 4-week audit | factory_like | Pass |
| D | Ranking kept | typical | Pass |
| D | Ranking kept | poor | **Fail** |
| D | Ranking kept | factory_like | **Fail** |
| D | Probabilities damaged | typical | Yes |
| D | Probabilities damaged | poor | Yes |
| D | Probabilities damaged | factory_like | Yes |

## Plain answers

- **A. Can we show a risk range? No.** Both versions are too narrow, even with complete records. The app shows the evidence behind the forecast instead.
- **B. Does the amount of evidence change how far a forecast can be trusted? Not materially for the selected model.** It does for a raw rate, at 14 and 30 days with recorded breakdowns as evidence. Shrinkage is the likely reason for the difference.
- **C. Can unlogged breakdowns be corrected for? Yes, in the simulator, if c comes from an audit.** Correcting when nothing is missing, or with a c that is too low, makes forecasts too high.
- **D. Do poor records hurt the ranking or the probabilities? Mostly the probabilities.** The ranking loss is small. It stays inside the limits only for `typical`. `factory_like` misses by 0.017 of a hit, a borderline case.

## A. Risk ranges

**Question:** can we show a range for a machine's risk, such as 18% to 30%? The range describes the machine's risk. It does not say whether the machine will break down.

**Test:** the share of machine-weeks whose range contains the simulator's true risk must be within 5 points of 80% and 90% overall, and within 10 points in every group by days observed.

**Answer: no range passes.** The app must not show one.

| Records | 80% range, 7 days | 80% range, 14 days | 80% range, 30 days | 90% range, 7 days | 90% range, 14 days | 90% range, 30 days |
| --- | --- | --- | --- | --- | --- | --- |
| complete, no correction | 68.9% | 69.1% | 72.3% | 79.7% | 80.2% | 83.3% |
| factory_like, no correction | 71.4% | 70.1% | 69.6% | 81.6% | 80.8% | 80.1% |
| factory_like, exact c | 72.9% | 73.3% | 74.6% | 83.6% | 84.4% | 85.5% |
| factory_like, 4-week audit c | 72.6% | 73.1% | 74.6% | 83.8% | 84.3% | 85.8% |
| typical, no correction | 70.5% | 69.0% | 66.6% | 80.9% | 79.9% | 77.7% |
| typical, 4-week audit c | 73.3% | 73.0% | 73.5% | 83.8% | 83.6% | 83.6% |
| poor, no correction | 49.4% | 45.3% | 41.4% | 61.4% | 57.9% | 54.5% |
| poor, 4-week audit c | 75.3% | 75.3% | 76.4% | 85.5% | 85.5% | 86.2% |
| complete, no correction, second k | 69.1% | 69.2% | 72.3% | 79.9% | 80.5% | 83.5% |
| factory_like, exact c, second k | 71.7% | 71.5% | 74.2% | 82.8% | 83.6% | 85.1% |

- **The ranges are too narrow, even with complete records.** On `complete`, the 80% range for 7 days contains the true risk 68.9% of the time (95% interval 66.0% to 71.8%). The true risk lies above the range in 13.7% of machine-weeks and below it in 17.4%, so a shift alone would not repair it.
- **The second k does not help.** It was chosen by likelihood instead of forecast score: 359 to 452 days, against 180 or 365 for the tuned k.
- **Likely reason, not tested here:** the method assumes that each machine has one constant breakdown rate. In the simulator, risk also changes with wear, age and maintenance. The ranges also leave out the uncertainty in the type rate and in the calibration.
- **Correction helps but is not enough.** Without it, ranges for `poor` contain the true risk about half the time or less (80% range).

Coverage by days observed. "Fail" means more than 10 points from the target:

| Records | Days observed | Machine-weeks | Machines | 80%, 7 d | 80%, 14 d | 80%, 30 d | 90%, 7 d | 90%, 14 d | 90%, 30 d |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| complete, no correction | 366-730 | 5,400 | 300 | 65% (fail) | 67% (fail) | 72% | 77% (fail) | 78% (fail) | 83% |
| complete, no correction | over 730 | 4,800 | 300 | 73% | 71% | 73% | 83% | 82% | 84% |
| factory_like, exact c | 0-90 | 647 | 80 | 81% | 79% | 79% | 91% | 91% | 90% |
| factory_like, exact c | 91-180 | 838 | 109 | 75% | 76% | 77% | 85% | 84% | 85% |
| factory_like, exact c | 181-365 | 1,632 | 132 | 73% | 74% | 75% | 84% | 84% | 85% |
| factory_like, exact c | 366-730 | 3,931 | 204 | 70% | 71% | 73% | 82% | 83% | 84% |
| factory_like, exact c | over 730 | 1,447 | 109 | 75% | 75% | 76% | 85% | 86% | 88% |

In `complete`, every machine has at least a year of records, so short histories can only be judged on `factory_like`.

![Range width against days observed](figure2_range_width.png)

*Figure 2. SIMULATED. More history makes the ranges narrower, but they are already too narrow. This figure is for the thesis, not for the app.*

### What the app shows instead

The fallback declared before the results: days observed, recorded breakdowns, and **how much of this estimate is from this machine's own record**, which is days / (days + k). The rest comes from the average of its machine type. It must never be called confidence or reliability.

| Days observed | Machine-weeks | Median days | Median recorded breakdowns | Median share from own record | Lowest to highest |
| --- | --- | --- | --- | --- | --- |
| 0-90 | 647 | 48 | 1 | 17% | 0% to 33% |
| 91-180 | 838 | 140 | 4 | 38% | 20% to 50% |
| 181-365 | 1,632 | 270 | 8 | 50% | 33% to 67% |
| 366-730 | 3,931 | 568 | 15 | 74% | 50% to 80% |
| over 730 | 1,447 | 785 | 22 | 68% | 67% to 71% |

The share depends on k, which was 180 in F1 and F2 and 365 in F3 and F4. That is why it does not rise in the last row, and why this number can jump when the model is refitted.

## B. Does the amount of evidence change how far a forecast can be trusted?

**Question:** at the same forecast, are machines with little history less well calibrated? The test adds evidence E to the recalibration: `logit P(y) = a + b*logit(p) + c*E + d*E*logit(p)`. "Effect" is the average change in probability when E is added. The limit is 0.02 (2 points).

**Answer for the selected model: no material effect, in all six tests. This is a null result.** `factory_like`, recorded labels:

| Evidence | Days ahead | Slope, little to much evidence | p | Adjusted p | Effect | Effect, 95th percentile | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| days observed | 7 | 0.77 to 1.07 | 0.415 | 1.000 | 0.004 | 0.009 | no material effect |
| days observed | 14 | 0.90 to 1.00 | 0.791 | 1.000 | 0.003 | 0.012 | no material effect |
| days observed | 30 | 0.83 to 1.04 | 0.537 | 1.000 | 0.005 | 0.016 | no material effect |
| recorded breakdowns | 7 | 0.81 to 1.05 | 0.337 | 1.000 | 0.004 | 0.008 | no material effect |
| recorded breakdowns | 14 | 0.94 to 0.97 | 0.881 | 1.000 | 0.002 | 0.011 | no material effect |
| recorded breakdowns | 30 | 0.83 to 1.07 | 0.415 | 1.000 | 0.007 | 0.017 | no material effect |

A slope of 1 is perfect. "Little" and "much" evidence are the 10th and 90th percentiles.

**Diagnostic: the same test on the raw rate** (breakdowns / days observed, no shrinkage):

| Evidence | Days ahead | Slope, little to much evidence | p | Adjusted p | Effect | Effect, 95th percentile | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| days observed | 7 | 0.76 to 1.54 | <0.001 | <0.001 | 0.012 | 0.016 | no material effect |
| days observed | 14 | 0.70 to 1.40 | <0.001 | <0.001 | 0.017 | 0.022 | unclear |
| days observed | 30 | 0.83 to 1.46 | <0.001 | <0.001 | 0.019 | 0.027 | unclear |
| recorded breakdowns | 7 | 0.64 to 1.62 | <0.001 | <0.001 | 0.015 | 0.019 | no material effect |
| recorded breakdowns | 14 | 0.59 to 1.44 | <0.001 | <0.001 | 0.021 | 0.026 | evidence matters |
| recorded breakdowns | 30 | 0.63 to 1.76 | <0.001 | <0.001 | 0.029 | 0.037 | evidence matters |

- The raw rate shows a clear statistical effect in all six tests (largest adjusted p <0.001): with little evidence its forecasts are too extreme. 2 of the 6 are also above the 2-point limit.
- **So the test can detect an evidence effect. The likely reason it finds none in the selected model is shrinkage**, which gives a machine with little history a forecast close to its type average. The difference between the two models was not tested directly.
- This does not show that evidence is unimportant. It suggests that the selected model already takes the amount of evidence into account.
- Secondary tests of the selected model (other presets, true labels, an intercept per fold): 1 of 78 have p < 0.05 before any adjustment (`complete`, recorded breakdowns, 7 days, p = 0.047). The largest effect is 0.010.
- Recorded breakdowns are already part of the forecast, so that test is harder to read than the one with days observed. In `complete`, days observed only measures calendar time.

## C. Correcting for breakdowns that were never written down

**Method:** `p_corrected = 1 - (1 - p)^(1/c)`, where c is the share of breakdowns that reach the record. A factory can estimate c with a short audit: someone independent counts every breakdown for a few weeks, and the count is compared with the book. The exact c here is about 0.91 (`typical`), 0.73 (`poor`) and 0.91 (`factory_like`).

**Answer: it works on all three presets with c from a 4-week audit.** The Brier score improves, and the average error is within 2 points at every horizon. Common rows, true labels:

| Records | c from | c | Brier | Change (95% interval) | ECE | Bias, 7 d | Bias, 14 d | Bias, 30 d | Worse on |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `complete` | no correction | 1.00 | 0.2040 |  | 0.021 | -0.006 | -0.007 | -0.009 |  |
| `complete` | c = 0.90 although nothing is missing | 0.90 | 0.2045 | +0.0005 (-0.0002 to +0.0012) | 0.030 | +0.014 | +0.024 | +0.027 | bias |
| `typical` | no correction | 1.00 | 0.2058 |  | 0.036 | -0.023 | -0.035 | -0.043 |  |
| `typical` | exact c | 0.91 | 0.2047 | -0.0011 (-0.0017 to -0.0005) | 0.021 | -0.006 | -0.008 | -0.011 |  |
| `typical` | audit 2 weeks | 0.91 | 0.2049 | -0.0009 (-0.0016 to -0.0002) | 0.024 | -0.006 | -0.009 | -0.011 |  |
| `typical` | audit 4 weeks | 0.90 | 0.2047 | -0.0011 (-0.0018 to -0.0004) | 0.021 | -0.004 | -0.005 | -0.007 |  |
| `typical` | audit 8 weeks | 0.90 | 0.2046 | -0.0011 (-0.0018 to -0.0004) | 0.020 | -0.004 | -0.006 | -0.008 |  |
| `typical` | exact c + 0.10 | 1.00 | 0.2058 | +0.0000 (+0.0000 to +0.0000) | 0.036 | -0.023 | -0.035 | -0.043 |  |
| `typical` | exact c - 0.10 | 0.81 | 0.2052 | -0.0005 (-0.0019 to +0.0009) | 0.028 | +0.017 | +0.026 | +0.030 |  |
| `poor` | no correction | 1.00 | 0.2159 |  | 0.096 | -0.061 | -0.098 | -0.128 |  |
| `poor` | exact c | 0.73 | 0.2063 | -0.0096 (-0.0117 to -0.0074) | 0.023 | -0.010 | -0.016 | -0.020 |  |
| `poor` | audit 2 weeks | 0.72 | 0.2062 | -0.0097 (-0.0120 to -0.0075) | 0.022 | -0.007 | -0.011 | -0.014 |  |
| `poor` | audit 4 weeks | 0.72 | 0.2062 | -0.0097 (-0.0120 to -0.0074) | 0.023 | -0.007 | -0.012 | -0.015 |  |
| `poor` | audit 8 weeks | 0.72 | 0.2062 | -0.0097 (-0.0120 to -0.0074) | 0.023 | -0.008 | -0.012 | -0.015 |  |
| `poor` | exact c + 0.10 | 0.83 | 0.2087 | -0.0073 (-0.0085 to -0.0060) | 0.052 | -0.033 | -0.051 | -0.065 |  |
| `poor` | exact c - 0.10 | 0.63 | 0.2069 | -0.0091 (-0.0122 to -0.0057) | 0.031 | +0.018 | +0.028 | +0.031 |  |
| `factory_like` | no correction | 1.00 | 0.2064 |  | 0.036 | -0.023 | -0.036 | -0.044 |  |
| `factory_like` | exact c | 0.91 | 0.2053 | -0.0012 (-0.0018 to -0.0005) | 0.019 | -0.007 | -0.010 | -0.011 |  |
| `factory_like` | audit 2 weeks | 0.91 | 0.2053 | -0.0011 (-0.0018 to -0.0004) | 0.021 | -0.007 | -0.010 | -0.011 |  |
| `factory_like` | audit 4 weeks | 0.90 | 0.2052 | -0.0012 (-0.0019 to -0.0004) | 0.019 | -0.004 | -0.006 | -0.006 |  |
| `factory_like` | audit 8 weeks | 0.90 | 0.2052 | -0.0012 (-0.0019 to -0.0005) | 0.017 | -0.004 | -0.007 | -0.007 |  |
| `factory_like` | exact c + 0.10 | 1.00 | 0.2064 | +0.0000 (+0.0000 to +0.0000) | 0.036 | -0.023 | -0.036 | -0.044 |  |
| `factory_like` | exact c - 0.10 | 0.81 | 0.2058 | -0.0006 (-0.0020 to +0.0009) | 0.028 | +0.016 | +0.025 | +0.030 |  |

Bias is the mean forecast minus the true rate. ECE is the average calibration error.

![Calibration curves by preset](figure1_calibration_by_preset.png)

*Figure 1. SIMULATED. Each point is one tenth of the machine-weeks, all folds together. Above the dashed line, the forecast is too low.*

### When it makes things worse

- **`complete`, c = 0.90 although nothing is missing:** worse on bias. Mean absolute bias rises from 0.008 to 0.022; Brier change +0.0005 (-0.0002 to +0.0012).
- **A c that is 0.10 too low** gives forecasts that are too high at every horizon and fails the 2-point bias limit on all three presets. For `typical` and `factory_like`, the Brier gain is no longer clear, because the interval includes 0.
- **A c that is 0.10 too high** leaves part of the problem in place. For `typical` and `factory_like` it reaches 1, so nothing is corrected.
- **Against the factory's own book, corrected forecasts look worse** (Brier +0.0006 to +0.0071), because the book misses the same breakdowns. Only an audit can confirm the correction.
- The correction does not change the order of machines when one c is used for the whole floor. It cannot improve ranking.

One c for all folds, tried from 0.30 to 1.00:

| Records | Best c | Range of c that lowers Brier | Best Brier change |
| --- | --- | --- | --- |
| `typical` | 0.89 | 0.79 to 0.99 | -0.0012 |
| `poor` | 0.70 | 0.50 to 0.99 | -0.0098 |
| `factory_like` | 0.88 | 0.79 to 0.99 | -0.0012 |

### How big an audit does a factory need?

**Descriptive only, not a pass/fail test.** 500 audits on random dates. "Lowers Brier" is the share of audits whose c improves the mean Brier score according to the sweep.

| Records | Who is audited | Weeks | Median breakdowns | c, middle 90% | Lowers Brier | Changes nothing (c = 1) | Raises Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `typical` | whole floor | 2 | 103 | 0.87 to 0.96 | 100.0% | 0.0% | 0.0% |
| `typical` | 50 machines | 2 | 23 | 0.80 to 1.00 | 82.0% | 13.4% | 4.6% |
| `typical` | whole floor | 4 | 196 | 0.88 to 0.95 | 100.0% | 0.0% | 0.0% |
| `typical` | 50 machines | 4 | 46 | 0.84 to 0.98 | 97.8% | 1.2% | 1.0% |
| `typical` | whole floor | 8 | 403 | 0.89 to 0.94 | 100.0% | 0.0% | 0.0% |
| `typical` | 50 machines | 8 | 91 | 0.86 to 0.96 | 100.0% | 0.0% | 0.0% |
| `poor` | whole floor | 2 | 72 | 0.67 to 0.82 | 100.0% | 0.0% | 0.0% |
| `poor` | 50 machines | 2 | 22 | 0.57 to 0.88 | 98.8% | 0.2% | 1.0% |
| `poor` | whole floor | 4 | 140 | 0.69 to 0.80 | 100.0% | 0.0% | 0.0% |
| `poor` | 50 machines | 4 | 45 | 0.62 to 0.84 | 100.0% | 0.0% | 0.0% |
| `poor` | whole floor | 8 | 310 | 0.70 to 0.76 | 100.0% | 0.0% | 0.0% |
| `poor` | 50 machines | 8 | 89 | 0.67 to 0.82 | 100.0% | 0.0% | 0.0% |
| `factory_like` | whole floor | 2 | 71 | 0.84 to 0.96 | 99.2% | 0.0% | 0.8% |
| `factory_like` | 50 machines | 2 | 22 | 0.80 to 1.00 | 80.6% | 15.2% | 4.2% |
| `factory_like` | whole floor | 4 | 135 | 0.88 to 0.95 | 100.0% | 0.0% | 0.0% |
| `factory_like` | 50 machines | 4 | 45 | 0.83 to 0.98 | 97.0% | 2.6% | 0.4% |
| `factory_like` | whole floor | 8 | 305 | 0.89 to 0.93 | 100.0% | 0.0% | 0.0% |
| `factory_like` | 50 machines | 8 | 88 | 0.86 to 0.96 | 100.0% | 0.0% | 0.0% |

- **Whole floor (up to 300 machines):** 2 weeks gave a useful c in at least 99.2% of audits.
- **50 machines:** at least 80.6% with 2 weeks, 97.0% with 4 weeks and 100.0% with 8 weeks. **For a small floor, plan for 4 to 8 weeks.**
- What counts is the number of breakdowns in the audit, about 45 for 50 machines in 4 weeks. A factory with fewer breakdowns needs longer.
- An audit with no breakdowns, or with none of them in the book, gives no usable c. Nothing is corrected then (c = 1).

**This is a best case.** The simulator misses breakdowns at random within a line, which is exactly what the formula assumes. In a real factory, short or easy repairs are probably missed more often. People may also write down more while they are being audited, which makes c too high.

## D. Do poor records hurt the ranking, or only the probabilities?

Each preset minus `complete`, on the same machine-weeks with true labels, mean over horizons and folds. No correction is applied. Limits: ±0.02 for average precision, ±0.5 for hits among the 10 highest-risk machines each week.

- **`typical`: ranking survives, probabilities do not.** Average precision -0.0049 (-0.0101 to -0.0001), Top-10 hits +0.09 (-0.415 to +0.352). Both intervals are inside the limits.
- **`poor`: ranking falls slightly, probabilities are damaged.** Average precision -0.0150 (-0.0238 to -0.0062), Top-10 hits -0.28 (-0.799 to +0.196). Outside the limit: Average precision and Top-10 hits.
- **`factory_like`: ranking falls slightly, probabilities are damaged.** Average precision -0.0095 (-0.0159 to -0.0032), Top-10 hits +0.04 (-0.517 to +0.332). Outside the limit: Top-10 hits.

| Records | Metric | complete | Preset | Difference (95% interval) | Interval inside the limit |
| --- | --- | --- | --- | --- | --- |
| `typical` | Average precision | 0.5161 | 0.5113 | -0.0049 (-0.0101 to -0.0001) | Yes |
| `typical` | Top-10 hits | 6.14 | 6.23 | +0.09 (-0.415 to +0.352) | Yes |
| `typical` | Brier | 0.2040 | 0.2058 | +0.0017 (+0.0008 to +0.0027) |  |
| `typical` | Bias | -0.0077 | -0.0335 | -0.0258 (-0.0289 to -0.0229) |  |
| `poor` | Average precision | 0.5161 | 0.5011 | -0.0150 (-0.0238 to -0.0062) | **No** |
| `poor` | Top-10 hits | 6.14 | 5.86 | -0.28 (-0.799 to +0.196) | **No** |
| `poor` | Brier | 0.2040 | 0.2159 | +0.0119 (+0.0093 to +0.0146) |  |
| `poor` | Bias | -0.0077 | -0.0955 | -0.0878 (-0.0928 to -0.0829) |  |
| `factory_like` | Average precision | 0.5161 | 0.5067 | -0.0095 (-0.0159 to -0.0032) | Yes |
| `factory_like` | Top-10 hits | 6.14 | 6.18 | +0.04 (-0.517 to +0.332) | **No** |
| `factory_like` | Brier | 0.2040 | 0.2064 | +0.0024 (+0.0013 to +0.0035) |  |
| `factory_like` | Bias | -0.0077 | -0.0343 | -0.0267 (-0.0305 to -0.0230) |  |

- **Probabilities are damaged far more clearly than ranking.** Bias passes the 2-point limit in all three presets, and part C shows that much of it can be repaired.
- "Survives" means that any loss is inside the limits, not that there is none. The average precision interval lies below 0 for `poor` and `factory_like`; for `typical` it only just does.
- The limits were fixed beforehand and are applied as written, even where a result only just misses one.
- **The Top-10 result for `factory_like` is a borderline case.** With other random draws it lands on either side of the limit. The declared result, with bootstrap seed 42, stands. Added after the results as a check, not a new rule, with bootstrap seeds 1, 2 and 3: `typical` -0.369 to +0.344, -0.413 to +0.333, -0.428 to +0.338; `poor` -0.768 to +0.194, -0.785 to +0.206, -0.769 to +0.223; `factory_like` -0.484 to +0.316, -0.479 to +0.334, -0.505 to +0.335.
- Top-10 intervals are approximate. A machine drawn twice takes two of the ten places, so the interval is not centred on the measured difference.

## Limits

- **One simulated factory.** The same frozen analysis should be repeated on the reserved seeds in the final evaluation.
- **Known beforehand:** Brier, average precision, bias and gap closed per preset were already in `MODEL_COMPARISON.md` when the limits were set. So the limits in part D, and the size of the bias that part C corrects, were not chosen blind. Coverage, the evidence tests, the correction, the audits, the Top-10 intervals and the average precision intervals are new.
- These folds were also used to choose the model.
- Weekly windows overlap. All intervals and tests therefore resample or group whole machines (2,000 draws; 500 for the effects in part B).
- Parts C and D use the 8,495 machine-weeks shared by all presets. Parts A and B use every evaluation row of a preset.
- A true risk counts as inside a range if it is within 0.001 of it. In a fully closed week the true 7-day risk is exactly 0, which no range can reach.
- Part B leaves out machine-weeks with 0 days observed or no planned working day in the window. Both have no usable log-odds or evidence.
- Files: `numbers.csv` (every number), `results.json`, `manifest.json` (hashes and package versions), and both figures as PNG and PDF.
