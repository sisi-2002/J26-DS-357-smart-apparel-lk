# Phase 6a: model comparison on the development folds

> **SIMULATED DATA** (seed 42, folds F1 to F4). These are not results from a real factory. The final test has not been run and its seeds have not been generated.

Protocol `protocol_v1` sha256 `7d5134bdae337296`; candidates sha256 `f4371c7bb2f74f68`. Written by `comparison/report.py`. Brier and ECE: lower is better. AP, ROC-AUC and Top-10: higher is better.

## Verdict

- **Selected: Shrunk past rate**, by the declared rule. Runner-up: Logistic regression.
- **It is a tie on Brier.** 2 models are within 0.001 of the lowest: Shrunk past rate, Logistic regression. Average precision decided, and the winner also has the lowest Brier.
- **A simple model wins.** The best learned model, Logistic regression, does not improve on it by the declared rule.
- Shrunk past rate minus Logistic regression, mean Brier: -0.0010 (-0.0017 to -0.0003); Shrunk past rate is better.
- On true labels, Shrunk past rate closes 56% of the floor-to-best gap and Logistic regression 48%. 100% cannot be reached (see the gap section).

## How much there was to gain

From `GAP_CHECK.md`, before any fitting. Common rows, true labels, mean of four folds. The best score uses the simulator's true probability. It knows hidden machine quality, wear and the maintenance that will really happen, so no model can reach it.

| Horizon | Best Brier | Floor Brier | Gap | Expected gap |
|---|---|---|---|---|
| 7 days | 0.1670 | 0.1737 | 0.0067 | 0.0073 |
| 14 days | 0.2263 | 0.2387 | 0.0124 | 0.0148 |
| 30 days | 0.2101 | 0.2271 | 0.0170 | 0.0188 |

Mean gap 0.0120 (95% interval 0.0093 to 0.0147).

## Primary cell: factory_like + breakdown_only

### Selection (recorded labels, calibrated probabilities)

Mean with equal weight per horizon and fold.

| Place | Model | Mean Brier | Above lowest | Within tie | Mean AP | Brier on true labels | Gap closed 7 / 14 / 30 | Gap closed, mean |
|---|---|---|---|---|---|---|---|---|
| 1 | Shrunk past rate | 0.2026 | 0.0000 | yes | 0.4789 | 0.2064 | 64% / 57% / 52% | 56% |
| 2 | Logistic regression | 0.2036 | 0.0010 | yes | 0.4761 | 0.2074 | 54% / 48% / 45% | 48% |
| 3 | XGBoost | 0.2044 | 0.0018 | no | 0.4733 | 0.2081 | 52% / 43% / 37% | 42% |
| 4 | HistGradientBoosting | 0.2046 | 0.0020 | no | 0.4714 | 0.2084 | 48% / 40% / 35% | 39% |
| 5 | Random Forest | 0.2051 | 0.0026 | no | 0.4694 | 0.2089 | 32% / 37% / 35% | 35% |
| 6 | Prevalence (floor) | 0.2104 | 0.0078 | no | 0.3938 | 0.2144 | -7% / -10% / -13% | -11% |

The gap uses true labels, but the models are trained on recorded ones, which miss some breakdowns. Part of the unclosed gap, and a negative value, can come from that. It never affects selection.

### Paired differences

First minus second, mean over horizons and folds, with 95% intervals from 2,000 draws of whole machines. A negative Brier difference favours the first. The winner was picked on these same rows and models are not refitted, so the intervals are too narrow and favour the winner.

| Comparison | Models | Brier, recorded | AP, recorded | Brier, true | AP, true |
|---|---|---|---|---|---|
| winner vs runner-up (also best learned model vs shrunk rate) | Shrunk past rate − Logistic regression | -0.0010 (-0.0017 to -0.0003) | +0.0028 (-0.0030 to +0.0065) | -0.0010 (-0.0017 to -0.0003) | +0.0028 (-0.0027 to +0.0065) |
| winner vs prevalence | Shrunk past rate − Prevalence (floor) | -0.0078 (-0.0102 to -0.0056) | +0.0851 (+0.0688 to +0.0996) | -0.0080 (-0.0104 to -0.0058) | +0.0845 (+0.0688 to +0.0991) |

### Scores per horizon and fold (recorded labels)

Top-10 hits are positives among the ten highest risks per week, out of 10. Capture is the share of all positive machines found; "max" is the most that ten picks could find.

**7 days**

| Model | Fold | Rows | Machines | Positives | Prevalence | Brier | AP | ROC-AUC | ECE | Top-10 hits | Top-10 capture |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Shrunk past rate | F1 | 2,107 | 242 | 433 | 0.206 | 0.1613 | 0.251 | 0.580 | 0.014 | 2.72 | 5.7% (max 20.8%) |
| Shrunk past rate | F2 | 2,291 | 263 | 468 | 0.204 | 0.1599 | 0.262 | 0.587 | 0.005 | 3.83 | 7.4% (max 19.2%) |
| Shrunk past rate | F3 | 2,108 | 266 | 457 | 0.217 | 0.1670 | 0.273 | 0.592 | 0.013 | 3.62 | 6.3% (max 17.5%) |
| Shrunk past rate | F4 | 1,989 | 254 | 382 | 0.192 | 0.1469 | 0.295 | 0.653 | 0.011 | 3.50 | 7.3% (max 18.3%) |
| **Shrunk past rate** | **Mean** |  |  |  | 0.205 | **0.1588** | 0.270 | 0.603 | 0.011 | 3.42 | 6.7% (max 19.0%) |
| Logistic regression | F1 | 2,107 | 242 | 433 | 0.206 | 0.1620 | 0.244 | 0.568 | 0.014 | 2.67 | 5.5% (max 20.8%) |
| Logistic regression | F2 | 2,291 | 263 | 468 | 0.204 | 0.1602 | 0.261 | 0.580 | 0.003 | 3.44 | 6.6% (max 19.2%) |
| Logistic regression | F3 | 2,108 | 266 | 457 | 0.217 | 0.1670 | 0.278 | 0.596 | 0.015 | 3.38 | 5.9% (max 17.5%) |
| Logistic regression | F4 | 1,989 | 254 | 382 | 0.192 | 0.1483 | 0.284 | 0.638 | 0.016 | 3.88 | 8.1% (max 18.3%) |
| **Logistic regression** | **Mean** |  |  |  | 0.205 | **0.1594** | 0.267 | 0.596 | 0.012 | 3.34 | 6.5% (max 19.0%) |
| XGBoost | F1 | 2,107 | 242 | 433 | 0.206 | 0.1618 | 0.248 | 0.572 | 0.007 | 2.22 | 4.6% (max 20.8%) |
| XGBoost | F2 | 2,291 | 263 | 468 | 0.204 | 0.1606 | 0.254 | 0.575 | 0.003 | 3.22 | 6.2% (max 19.2%) |
| XGBoost | F3 | 2,108 | 266 | 457 | 0.217 | 0.1677 | 0.269 | 0.575 | 0.009 | 3.00 | 5.3% (max 17.5%) |
| XGBoost | F4 | 1,989 | 254 | 382 | 0.192 | 0.1483 | 0.288 | 0.638 | 0.022 | 3.62 | 7.6% (max 18.3%) |
| **XGBoost** | **Mean** |  |  |  | 0.205 | **0.1596** | 0.265 | 0.590 | 0.010 | 3.02 | 5.9% (max 19.0%) |
| HistGradientBoosting | F1 | 2,107 | 242 | 433 | 0.206 | 0.1622 | 0.242 | 0.571 | 0.015 | 2.56 | 5.3% (max 20.8%) |
| HistGradientBoosting | F2 | 2,291 | 263 | 468 | 0.204 | 0.1604 | 0.262 | 0.580 | 0.003 | 3.22 | 6.2% (max 19.2%) |
| HistGradientBoosting | F3 | 2,108 | 266 | 457 | 0.217 | 0.1682 | 0.262 | 0.562 | 0.008 | 3.00 | 5.3% (max 17.5%) |
| HistGradientBoosting | F4 | 1,989 | 254 | 382 | 0.192 | 0.1484 | 0.282 | 0.635 | 0.018 | 3.62 | 7.6% (max 18.3%) |
| **HistGradientBoosting** | **Mean** |  |  |  | 0.205 | **0.1598** | 0.262 | 0.587 | 0.011 | 3.10 | 6.1% (max 19.0%) |
| Random Forest | F1 | 2,107 | 242 | 433 | 0.206 | 0.1626 | 0.245 | 0.572 | 0.029 | 2.11 | 4.4% (max 20.8%) |
| Random Forest | F2 | 2,291 | 263 | 468 | 0.204 | 0.1608 | 0.253 | 0.574 | 0.004 | 3.22 | 6.2% (max 19.2%) |
| Random Forest | F3 | 2,108 | 266 | 457 | 0.217 | 0.1675 | 0.271 | 0.584 | 0.010 | 3.25 | 5.7% (max 17.5%) |
| Random Forest | F4 | 1,989 | 254 | 382 | 0.192 | 0.1523 | 0.272 | 0.599 | 0.025 | 3.62 | 7.6% (max 18.3%) |
| **Random Forest** | **Mean** |  |  |  | 0.205 | **0.1608** | 0.260 | 0.583 | 0.017 | 3.05 | 6.0% (max 19.0%) |
| Prevalence (floor) | F1 | 2,107 | 242 | 433 | 0.206 | 0.1643 | 0.206 | 0.500 | 0.031 | 2.06 | 4.3% (max 20.8%) |
| Prevalence (floor) | F2 | 2,291 | 263 | 468 | 0.204 | 0.1625 | 0.204 | 0.500 | 0.001 | 2.04 | 3.9% (max 19.2%) |
| Prevalence (floor) | F3 | 2,108 | 266 | 457 | 0.217 | 0.1700 | 0.217 | 0.500 | 0.013 | 2.17 | 3.8% (max 17.5%) |
| Prevalence (floor) | F4 | 1,989 | 254 | 382 | 0.192 | 0.1558 | 0.192 | 0.500 | 0.025 | 1.92 | 4.0% (max 18.3%) |
| **Prevalence (floor)** | **Mean** |  |  |  | 0.205 | **0.1631** | 0.205 | 0.500 | 0.017 | 2.05 | 4.0% (max 19.0%) |

**14 days**

| Model | Fold | Rows | Machines | Positives | Prevalence | Brier | AP | ROC-AUC | ECE | Top-10 hits | Top-10 capture |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Shrunk past rate | F1 | 2,107 | 242 | 753 | 0.357 | 0.2245 | 0.425 | 0.590 | 0.009 | 5.17 | 6.2% (max 12.0%) |
| Shrunk past rate | F2 | 2,291 | 263 | 843 | 0.368 | 0.2265 | 0.448 | 0.593 | 0.009 | 5.78 | 6.2% (max 10.7%) |
| Shrunk past rate | F3 | 2,108 | 266 | 788 | 0.374 | 0.2263 | 0.459 | 0.609 | 0.017 | 6.12 | 6.2% (max 10.2%) |
| Shrunk past rate | F4 | 1,989 | 254 | 686 | 0.345 | 0.2153 | 0.467 | 0.628 | 0.020 | 6.00 | 7.0% (max 11.7%) |
| **Shrunk past rate** | **Mean** |  |  |  | 0.361 | **0.2231** | 0.450 | 0.605 | 0.014 | 5.77 | 6.4% (max 11.1%) |
| Logistic regression | F1 | 2,107 | 242 | 753 | 0.357 | 0.2269 | 0.416 | 0.576 | 0.029 | 5.22 | 6.2% (max 12.0%) |
| Logistic regression | F2 | 2,291 | 263 | 843 | 0.368 | 0.2273 | 0.449 | 0.587 | 0.015 | 5.44 | 5.8% (max 10.7%) |
| Logistic regression | F3 | 2,108 | 266 | 788 | 0.374 | 0.2266 | 0.464 | 0.611 | 0.010 | 5.88 | 6.0% (max 10.2%) |
| Logistic regression | F4 | 1,989 | 254 | 686 | 0.345 | 0.2166 | 0.462 | 0.616 | 0.013 | 6.00 | 7.0% (max 11.7%) |
| **Logistic regression** | **Mean** |  |  |  | 0.361 | **0.2244** | 0.448 | 0.598 | 0.016 | 5.64 | 6.3% (max 11.1%) |
| XGBoost | F1 | 2,107 | 242 | 753 | 0.357 | 0.2264 | 0.418 | 0.580 | 0.020 | 4.11 | 4.9% (max 12.0%) |
| XGBoost | F2 | 2,291 | 263 | 843 | 0.368 | 0.2280 | 0.443 | 0.584 | 0.016 | 5.22 | 5.6% (max 10.7%) |
| XGBoost | F3 | 2,108 | 266 | 788 | 0.374 | 0.2280 | 0.456 | 0.600 | 0.016 | 5.50 | 5.6% (max 10.2%) |
| XGBoost | F4 | 1,989 | 254 | 686 | 0.345 | 0.2184 | 0.457 | 0.610 | 0.025 | 6.00 | 7.0% (max 11.7%) |
| **XGBoost** | **Mean** |  |  |  | 0.361 | **0.2252** | 0.443 | 0.593 | 0.019 | 5.21 | 5.8% (max 11.1%) |
| HistGradientBoosting | F1 | 2,107 | 242 | 753 | 0.357 | 0.2261 | 0.416 | 0.582 | 0.010 | 4.44 | 5.3% (max 12.0%) |
| HistGradientBoosting | F2 | 2,291 | 263 | 843 | 0.368 | 0.2280 | 0.443 | 0.585 | 0.019 | 5.11 | 5.5% (max 10.7%) |
| HistGradientBoosting | F3 | 2,108 | 266 | 788 | 0.374 | 0.2286 | 0.450 | 0.591 | 0.014 | 5.50 | 5.6% (max 10.2%) |
| HistGradientBoosting | F4 | 1,989 | 254 | 686 | 0.345 | 0.2189 | 0.455 | 0.609 | 0.035 | 6.00 | 7.0% (max 11.7%) |
| **HistGradientBoosting** | **Mean** |  |  |  | 0.361 | **0.2254** | 0.441 | 0.592 | 0.019 | 5.26 | 5.8% (max 11.1%) |
| Random Forest | F1 | 2,107 | 242 | 753 | 0.357 | 0.2268 | 0.414 | 0.581 | 0.035 | 4.11 | 4.9% (max 12.0%) |
| Random Forest | F2 | 2,291 | 263 | 843 | 0.368 | 0.2286 | 0.438 | 0.580 | 0.011 | 5.22 | 5.6% (max 10.7%) |
| Random Forest | F3 | 2,108 | 266 | 788 | 0.374 | 0.2284 | 0.454 | 0.597 | 0.009 | 5.00 | 5.1% (max 10.2%) |
| Random Forest | F4 | 1,989 | 254 | 686 | 0.345 | 0.2198 | 0.454 | 0.599 | 0.031 | 6.12 | 7.1% (max 11.7%) |
| **Random Forest** | **Mean** |  |  |  | 0.361 | **0.2259** | 0.440 | 0.589 | 0.022 | 5.11 | 5.7% (max 11.1%) |
| Prevalence (floor) | F1 | 2,107 | 242 | 753 | 0.357 | 0.2310 | 0.357 | 0.500 | 0.037 | 3.57 | 4.3% (max 12.0%) |
| Prevalence (floor) | F2 | 2,291 | 263 | 843 | 0.368 | 0.2327 | 0.368 | 0.500 | 0.011 | 3.68 | 3.9% (max 10.7%) |
| Prevalence (floor) | F3 | 2,108 | 266 | 788 | 0.374 | 0.2341 | 0.374 | 0.500 | 0.006 | 3.74 | 3.8% (max 10.2%) |
| Prevalence (floor) | F4 | 1,989 | 254 | 686 | 0.345 | 0.2268 | 0.345 | 0.500 | 0.029 | 3.46 | 4.0% (max 11.7%) |
| **Prevalence (floor)** | **Mean** |  |  |  | 0.361 | **0.2312** | 0.361 | 0.500 | 0.021 | 3.61 | 4.0% (max 11.1%) |

**30 days**

| Model | Fold | Rows | Machines | Positives | Prevalence | Brier | AP | ROC-AUC | ECE | Top-10 hits | Top-10 capture |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Shrunk past rate | F1 | 2,107 | 242 | 1,284 | 0.609 | 0.2285 | 0.696 | 0.614 | 0.020 | 8.39 | 5.9% (max 7.0%) |
| Shrunk past rate | F2 | 2,291 | 263 | 1,397 | 0.610 | 0.2268 | 0.715 | 0.627 | 0.014 | 8.89 | 5.7% (max 6.4%) |
| Shrunk past rate | F3 | 2,108 | 266 | 1,311 | 0.622 | 0.2227 | 0.716 | 0.636 | 0.033 | 8.38 | 5.1% (max 6.1%) |
| Shrunk past rate | F4 | 1,989 | 254 | 1,237 | 0.622 | 0.2253 | 0.739 | 0.625 | 0.023 | 8.88 | 5.7% (max 6.5%) |
| **Shrunk past rate** | **Mean** |  |  |  | 0.616 | **0.2258** | 0.716 | 0.625 | 0.022 | 8.63 | 5.6% (max 6.5%) |
| Logistic regression | F1 | 2,107 | 242 | 1,284 | 0.609 | 0.2311 | 0.688 | 0.603 | 0.031 | 8.00 | 5.6% (max 7.0%) |
| Logistic regression | F2 | 2,291 | 263 | 1,397 | 0.610 | 0.2272 | 0.713 | 0.623 | 0.018 | 8.44 | 5.4% (max 6.4%) |
| Logistic regression | F3 | 2,108 | 266 | 1,311 | 0.622 | 0.2232 | 0.721 | 0.638 | 0.030 | 8.00 | 4.9% (max 6.1%) |
| Logistic regression | F4 | 1,989 | 254 | 1,237 | 0.622 | 0.2264 | 0.732 | 0.616 | 0.026 | 9.00 | 5.8% (max 6.5%) |
| **Logistic regression** | **Mean** |  |  |  | 0.616 | **0.2270** | 0.714 | 0.620 | 0.026 | 8.36 | 5.4% (max 6.5%) |
| XGBoost | F1 | 2,107 | 242 | 1,284 | 0.609 | 0.2312 | 0.688 | 0.604 | 0.022 | 7.56 | 5.3% (max 7.0%) |
| XGBoost | F2 | 2,291 | 263 | 1,397 | 0.610 | 0.2294 | 0.707 | 0.616 | 0.025 | 8.33 | 5.4% (max 6.4%) |
| XGBoost | F3 | 2,108 | 266 | 1,311 | 0.622 | 0.2243 | 0.723 | 0.634 | 0.040 | 8.62 | 5.3% (max 6.1%) |
| XGBoost | F4 | 1,989 | 254 | 1,237 | 0.622 | 0.2286 | 0.728 | 0.615 | 0.049 | 8.50 | 5.5% (max 6.5%) |
| **XGBoost** | **Mean** |  |  |  | 0.616 | **0.2284** | 0.712 | 0.617 | 0.034 | 8.25 | 5.4% (max 6.5%) |
| HistGradientBoosting | F1 | 2,107 | 242 | 1,284 | 0.609 | 0.2318 | 0.687 | 0.600 | 0.020 | 7.33 | 5.1% (max 7.0%) |
| HistGradientBoosting | F2 | 2,291 | 263 | 1,397 | 0.610 | 0.2297 | 0.702 | 0.613 | 0.018 | 8.33 | 5.4% (max 6.4%) |
| HistGradientBoosting | F3 | 2,108 | 266 | 1,311 | 0.622 | 0.2245 | 0.725 | 0.632 | 0.038 | 8.62 | 5.3% (max 6.1%) |
| HistGradientBoosting | F4 | 1,989 | 254 | 1,237 | 0.622 | 0.2282 | 0.731 | 0.616 | 0.045 | 8.62 | 5.6% (max 6.5%) |
| **HistGradientBoosting** | **Mean** |  |  |  | 0.616 | **0.2285** | 0.711 | 0.616 | 0.030 | 8.23 | 5.3% (max 6.5%) |
| Random Forest | F1 | 2,107 | 242 | 1,284 | 0.609 | 0.2312 | 0.689 | 0.606 | 0.027 | 8.00 | 5.6% (max 7.0%) |
| Random Forest | F2 | 2,291 | 263 | 1,397 | 0.610 | 0.2308 | 0.700 | 0.600 | 0.008 | 8.11 | 5.2% (max 6.4%) |
| Random Forest | F3 | 2,108 | 266 | 1,311 | 0.622 | 0.2255 | 0.715 | 0.627 | 0.036 | 7.88 | 4.8% (max 6.1%) |
| Random Forest | F4 | 1,989 | 254 | 1,237 | 0.622 | 0.2276 | 0.729 | 0.608 | 0.029 | 9.12 | 5.9% (max 6.5%) |
| **Random Forest** | **Mean** |  |  |  | 0.616 | **0.2288** | 0.708 | 0.610 | 0.025 | 8.28 | 5.4% (max 6.5%) |
| Prevalence (floor) | F1 | 2,107 | 242 | 1,284 | 0.609 | 0.2392 | 0.609 | 0.500 | 0.034 | 6.09 | 4.3% (max 7.0%) |
| Prevalence (floor) | F2 | 2,291 | 263 | 1,397 | 0.610 | 0.2379 | 0.610 | 0.500 | 0.000 | 6.10 | 3.9% (max 6.4%) |
| Prevalence (floor) | F3 | 2,108 | 266 | 1,311 | 0.622 | 0.2353 | 0.622 | 0.500 | 0.012 | 6.22 | 3.8% (max 6.1%) |
| Prevalence (floor) | F4 | 1,989 | 254 | 1,237 | 0.622 | 0.2351 | 0.622 | 0.500 | 0.000 | 6.22 | 4.0% (max 6.5%) |
| **Prevalence (floor)** | **Mean** |  |  |  | 0.616 | **0.2369** | 0.616 | 0.500 | 0.012 | 6.16 | 4.0% (max 6.5%) |

### With and without closure windows (recorded labels)

Only the folds where closures occur: F4 for 7 and 14 days, F2 and F4 for 30 days.

| Model | Horizon | Fold | Rows | Rows, no closure | Prevalence | no closure | Brier | no closure | AP | no closure | ECE | no closure |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Shrunk past rate | 7 | F4 | 1,989 | 1,483 | 0.192 | 0.220 | 0.1469 | 0.1688 | 0.295 | 0.286 | 0.011 | 0.011 |
| Shrunk past rate | 14 | F4 | 1,989 | 1,483 | 0.345 | 0.384 | 0.2153 | 0.2298 | 0.467 | 0.484 | 0.020 | 0.022 |
| Shrunk past rate | 30 | F2 | 2,291 | 1,773 | 0.610 | 0.626 | 0.2268 | 0.2229 | 0.715 | 0.727 | 0.014 | 0.024 |
| Shrunk past rate | 30 | F4 | 1,989 | 1,483 | 0.622 | 0.643 | 0.2253 | 0.2199 | 0.739 | 0.756 | 0.023 | 0.020 |
| Logistic regression | 7 | F4 | 1,989 | 1,483 | 0.192 | 0.220 | 0.1483 | 0.1693 | 0.284 | 0.280 | 0.016 | 0.012 |
| Logistic regression | 14 | F4 | 1,989 | 1,483 | 0.345 | 0.384 | 0.2166 | 0.2309 | 0.462 | 0.478 | 0.013 | 0.014 |
| Logistic regression | 30 | F2 | 2,291 | 1,773 | 0.610 | 0.626 | 0.2272 | 0.2253 | 0.713 | 0.718 | 0.018 | 0.027 |
| Logistic regression | 30 | F4 | 1,989 | 1,483 | 0.622 | 0.643 | 0.2264 | 0.2205 | 0.732 | 0.748 | 0.026 | 0.019 |
| XGBoost | 7 | F4 | 1,989 | 1,483 | 0.192 | 0.220 | 0.1483 | 0.1698 | 0.288 | 0.275 | 0.022 | 0.019 |
| XGBoost | 14 | F4 | 1,989 | 1,483 | 0.345 | 0.384 | 0.2184 | 0.2318 | 0.457 | 0.473 | 0.025 | 0.030 |
| XGBoost | 30 | F2 | 2,291 | 1,773 | 0.610 | 0.626 | 0.2294 | 0.2263 | 0.707 | 0.719 | 0.025 | 0.033 |
| XGBoost | 30 | F4 | 1,989 | 1,483 | 0.622 | 0.643 | 0.2286 | 0.2216 | 0.728 | 0.745 | 0.049 | 0.045 |
| HistGradientBoosting | 7 | F4 | 1,989 | 1,483 | 0.192 | 0.220 | 0.1484 | 0.1702 | 0.282 | 0.272 | 0.018 | 0.016 |
| HistGradientBoosting | 14 | F4 | 1,989 | 1,483 | 0.345 | 0.384 | 0.2189 | 0.2325 | 0.455 | 0.473 | 0.035 | 0.041 |
| HistGradientBoosting | 30 | F2 | 2,291 | 1,773 | 0.610 | 0.626 | 0.2297 | 0.2266 | 0.702 | 0.713 | 0.018 | 0.023 |
| HistGradientBoosting | 30 | F4 | 1,989 | 1,483 | 0.622 | 0.643 | 0.2282 | 0.2209 | 0.731 | 0.749 | 0.045 | 0.041 |
| Random Forest | 7 | F4 | 1,989 | 1,483 | 0.192 | 0.220 | 0.1523 | 0.1698 | 0.272 | 0.279 | 0.025 | 0.014 |
| Random Forest | 14 | F4 | 1,989 | 1,483 | 0.345 | 0.384 | 0.2198 | 0.2320 | 0.454 | 0.477 | 0.031 | 0.025 |
| Random Forest | 30 | F2 | 2,291 | 1,773 | 0.610 | 0.626 | 0.2308 | 0.2272 | 0.700 | 0.710 | 0.008 | 0.012 |
| Random Forest | 30 | F4 | 1,989 | 1,483 | 0.622 | 0.643 | 0.2276 | 0.2217 | 0.729 | 0.747 | 0.029 | 0.021 |
| Prevalence (floor) | 7 | F4 | 1,989 | 1,483 | 0.192 | 0.220 | 0.1558 | 0.1715 | 0.192 | 0.220 | 0.025 | 0.003 |
| Prevalence (floor) | 14 | F4 | 1,989 | 1,483 | 0.345 | 0.384 | 0.2268 | 0.2366 | 0.345 | 0.384 | 0.029 | 0.010 |
| Prevalence (floor) | 30 | F2 | 2,291 | 1,773 | 0.610 | 0.626 | 0.2379 | 0.2344 | 0.610 | 0.626 | 0.000 | 0.017 |
| Prevalence (floor) | 30 | F4 | 1,989 | 1,483 | 0.622 | 0.643 | 0.2351 | 0.2301 | 0.622 | 0.643 | 0.000 | 0.021 |

### Ordering of p7, p14 and p30

All six candidates use the three-stage form, so violations are impossible by design. As a check, the learned models were refitted separately for each horizon with the settings tuned for the staged form (not retuned).

| Model | Rows | Violations, staged | Violations, separate | Mean Brier, staged | Mean Brier, separate |
|---|---|---|---|---|---|
| Logistic regression | 8,495 | 0 | 0 (0.00%) | 0.2036 | 0.2035 |
| Random Forest | 8,495 | 0 | 0 (0.00%) | 0.2051 | 0.2050 |
| HistGradientBoosting | 8,495 | 0 | 136 (1.60%) | 0.2046 | 0.2045 |
| XGBoost | 8,495 | 0 | 55 (0.65%) | 0.2044 | 0.2043 |

### Settings chosen inside each training block

| Model | F1 | F2 | F3 | F4 |
|---|---|---|---|---|
| Shrunk past rate | k=180 | k=180 | k=365 | k=365 |
| Logistic regression | C=0.01 | C=0.01 | C=0.01 | C=0.001 |
| Random Forest | min_samples_leaf=150 | min_samples_leaf=50 | min_samples_leaf=50 | min_samples_leaf=150 |
| HistGradientBoosting | max_leaf_nodes=4, max_iter=50 | max_leaf_nodes=4, max_iter=50 | max_leaf_nodes=4, max_iter=150 | max_leaf_nodes=4, max_iter=50 |
| XGBoost | max_depth=2, n_estimators=50 | max_depth=2, n_estimators=50 | max_depth=2, n_estimators=150 | max_depth=2, n_estimators=50 |

Calibration slopes per stage (1 = no change needed, below 1 = the raw model was too spread out, below 0 = the ranking was reversed):

| Model | F1 | F2 | F3 | F4 |
|---|---|---|---|---|
| Shrunk past rate | 0.91 / 0.93 / 0.99 | 0.80 / 0.82 / 0.86 | 1.07 / 0.99 / 1.04 | 1.07 / 1.20 / 1.10 |
| Logistic regression | 0.94 / 1.19 / 0.99 | 0.75 / 0.78 / 0.74 | 0.86 / 0.83 / 0.90 | 1.08 / 1.14 / 1.11 |
| Random Forest | 1.48 / 1.71 / 1.54 | 0.85 / 0.95 / 0.90 | 0.92 / 0.80 / 0.94 | 1.12 / 1.10 / 1.27 |
| HistGradientBoosting | 1.01 / 1.37 / 1.45 | 0.94 / 1.08 / 1.00 | 0.80 / 0.84 / 0.96 | 1.17 / 1.67 / 1.23 |
| XGBoost | 0.95 / 1.46 / 1.34 | 1.03 / 1.05 / 0.86 | 0.75 / 0.77 / 1.00 | 1.28 / 1.50 / 1.16 |

## All cells

Mean Brier over horizons and folds, each cell's own rows, recorded labels. The selected type, Shrunk past rate, is the main result in every cell. The last columns apply the same rule within each cell (secondary). Do not compare rows of different presets here: their labels and machines differ.

| Preset | Feature set | Prevalence (floor) | Shrunk past rate | Logistic regression | Random Forest | HistGradientBoosting | XGBoost | Winner of the cell | Tied with it |
|---|---|---|---|---|---|---|---|---|---|
| complete | breakdown_only | 0.2129 | **0.2043** | 0.2049 | 0.2063 | 0.2060 | 0.2059 | Shrunk past rate | Logistic regression |
| complete | breakdown_only_nocal | 0.2126 | **0.2056** | 0.2064 | 0.2070 | 0.2070 | 0.2071 | Shrunk past rate | Logistic regression |
| complete | full | 0.2129 | **0.2043** | 0.2049 | 0.2068 | 0.2062 | 0.2060 | Shrunk past rate | Logistic regression |
| typical | breakdown_only | 0.2103 | **0.2020** | 0.2026 | 0.2042 | 0.2037 | 0.2034 | Logistic regression | Shrunk past rate |
| typical | breakdown_only_nocal | 0.2101 | **0.2032** | 0.2038 | 0.2047 | 0.2046 | 0.2044 | Logistic regression | Shrunk past rate |
| typical | full | 0.2103 | **0.2020** | 0.2029 | 0.2045 | 0.2037 | 0.2035 | Logistic regression | Shrunk past rate |
| poor | breakdown_only | 0.1993 | **0.1916** | 0.1920 | 0.1935 | 0.1930 | 0.1929 | Logistic regression | Shrunk past rate |
| poor | breakdown_only_nocal | 0.1992 | **0.1927** | 0.1931 | 0.1939 | 0.1939 | 0.1938 | Shrunk past rate | Logistic regression |
| poor | full | 0.1993 | **0.1916** | 0.1920 | 0.1935 | 0.1930 | 0.1931 | Logistic regression | Shrunk past rate |
| factory_like | breakdown_only | 0.2104 | **0.2026** | 0.2036 | 0.2051 | 0.2046 | 0.2044 | Shrunk past rate | Logistic regression |
| factory_like | breakdown_only_nocal | 0.2101 | **0.2038** | 0.2048 | 0.2055 | 0.2056 | 0.2055 | Shrunk past rate | – |
| factory_like | full | 0.2104 | **0.2026** | 0.2040 | 0.2048 | 0.2046 | 0.2045 | Shrunk past rate | – |

`breakdown_only_nocal` cannot see closures and is also fitted without closure windows. Any difference from `breakdown_only` mixes both changes, so it does not measure what the calendar is worth. Under `factory_like`, `full` adds only fault features. The shrunk rate uses only breakdown counts, days observed, type and planned working days, so `full` and `breakdown_only` give it the same result.

Mean average precision, same rows:

| Preset | Feature set | Prevalence (floor) | Shrunk past rate | Logistic regression | Random Forest | HistGradientBoosting | XGBoost |
|---|---|---|---|---|---|---|---|
| complete | breakdown_only | 0.4215 | 0.5148 | 0.5129 | 0.5076 | 0.5095 | 0.5085 |
| complete | breakdown_only_nocal | 0.4215 | 0.5092 | 0.5067 | 0.5029 | 0.5038 | 0.5041 |
| complete | full | 0.4215 | 0.5148 | 0.5141 | 0.5058 | 0.5077 | 0.5076 |
| typical | breakdown_only | 0.3939 | 0.4835 | 0.4844 | 0.4764 | 0.4764 | 0.4799 |
| typical | breakdown_only_nocal | 0.3939 | 0.4785 | 0.4792 | 0.4731 | 0.4720 | 0.4754 |
| typical | full | 0.3939 | 0.4835 | 0.4840 | 0.4739 | 0.4764 | 0.4786 |
| poor | breakdown_only | 0.3325 | 0.4235 | 0.4242 | 0.4150 | 0.4203 | 0.4212 |
| poor | breakdown_only_nocal | 0.3325 | 0.4186 | 0.4177 | 0.4115 | 0.4165 | 0.4163 |
| poor | full | 0.3325 | 0.4235 | 0.4264 | 0.4142 | 0.4201 | 0.4206 |
| factory_like | breakdown_only | 0.3938 | 0.4789 | 0.4761 | 0.4694 | 0.4714 | 0.4733 |
| factory_like | breakdown_only_nocal | 0.3938 | 0.4728 | 0.4687 | 0.4658 | 0.4652 | 0.4652 |
| factory_like | full | 0.3938 | 0.4789 | 0.4733 | 0.4684 | 0.4710 | 0.4716 |

## Effect of record quality (true labels, common rows)

Shrunk past rate in every cell, scored on the same 8,495 machine-weeks. This is the declared comparison between presets.

- **Trained on recorded labels:** the total effect of poor records.
- **Trained on true labels:** the same recorded features, but true labels for training and calibration. **IMPOSSIBLE IN A REAL FACTORY.** It separates damage to the features from damage to the labels, and is never used for selection.
- **A negative gap closed** means worse than a constant that knows the true breakdown rate. The column "mean forecast minus true rate" shows how much of this comes from breakdowns that were never logged.

| Feature set | Preset | Brier 7 | Brier 14 | Brier 30 | Mean Brier | Gap closed | Mean AP | Mean forecast minus true rate | Mean Brier, true-label training | Gap closed, true-label training |
|---|---|---|---|---|---|---|---|---|---|---|
| breakdown_only | complete | 0.1684 | 0.2293 | 0.2144 | 0.2040 | 76% | 0.5161 | -0.008 | 0.2040 | 76% |
| breakdown_only | typical | 0.1691 | 0.2309 | 0.2173 | 0.2058 | 61% | 0.5113 | -0.033 | 0.2047 | 70% |
| breakdown_only | poor | 0.1731 | 0.2408 | 0.2339 | 0.2159 | -23% | 0.5011 | -0.096 | 0.2061 | 58% |
| breakdown_only | factory_like | 0.1694 | 0.2315 | 0.2183 | 0.2064 | 56% | 0.5067 | -0.034 | 0.2052 | 66% |
| breakdown_only_nocal | complete | 0.1702 | 0.2307 | 0.2151 | 0.2054 | 65% | 0.5099 | +0.004 | 0.2054 | 65% |
| breakdown_only_nocal | typical | 0.1706 | 0.2316 | 0.2171 | 0.2064 | 56% | 0.5051 | -0.022 | 0.2060 | 59% |
| breakdown_only_nocal | poor | 0.1741 | 0.2402 | 0.2316 | 0.2153 | -18% | 0.4942 | -0.085 | 0.2075 | 47% |
| breakdown_only_nocal | factory_like | 0.1710 | 0.2322 | 0.2179 | 0.2070 | 51% | 0.5003 | -0.023 | 0.2066 | 54% |
| full | complete | 0.1684 | 0.2293 | 0.2144 | 0.2040 | 76% | 0.5161 | -0.008 | 0.2040 | 76% |
| full | typical | 0.1691 | 0.2309 | 0.2173 | 0.2058 | 61% | 0.5113 | -0.033 | 0.2047 | 70% |
| full | poor | 0.1731 | 0.2408 | 0.2339 | 0.2159 | -23% | 0.5011 | -0.096 | 0.2061 | 58% |
| full | factory_like | 0.1694 | 0.2315 | 0.2183 | 0.2064 | 56% | 0.5067 | -0.034 | 0.2052 | 66% |

Paired difference from `complete` records, mean Brier on true labels (positive = worse than complete records):

| Feature set | Comparison | Difference (95% interval) |
|---|---|---|
| breakdown_only | typical − complete | +0.0017 (+0.0008 to +0.0027) |
| breakdown_only | poor − complete | +0.0119 (+0.0093 to +0.0146) |
| breakdown_only | factory_like − complete | +0.0024 (+0.0013 to +0.0035) |
| breakdown_only_nocal | typical − complete | +0.0011 (+0.0002 to +0.0020) |
| breakdown_only_nocal | poor − complete | +0.0100 (+0.0074 to +0.0126) |
| breakdown_only_nocal | factory_like − complete | +0.0017 (+0.0006 to +0.0027) |
| full | typical − complete | +0.0017 (+0.0008 to +0.0027) |
| full | poor − complete | +0.0119 (+0.0093 to +0.0146) |
| full | factory_like − complete | +0.0024 (+0.0013 to +0.0035) |

## Limits

- One simulated factory (seed 42). The reserved seeds will show how far this carries over.
- Weekly windows overlap, so the number of machines, not rows, is the real sample size.
- The simulator's settings are mostly assumptions, still to be reviewed by the maintenance expert.
- The simulator gives every machine a lasting hidden quality and a rate that depends on its type. That is close to what the shrunk rate assumes, so this data may favour it. Real machines may behave differently.
- Many comparisons are shown. Only the primary cell was used to choose a model type.
- Files: `metrics.csv` has every score; `manifest.json` has settings, hashes and package versions. Fitting took 56 minutes of computing time for the recorded-label models.
