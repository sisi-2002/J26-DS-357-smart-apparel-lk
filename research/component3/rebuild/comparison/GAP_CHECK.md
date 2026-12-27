# Gap check: how much is there to gain?

> **SIMULATED DATA with hidden ground truth.** Done before any model was fitted. Written by `comparison/gap.py`.

- **Best:** Brier of the simulator's true probability on true labels. No model can reach it: the true probability knows each machine's hidden quality and wear, and the preventive maintenance that will really happen in the window.
- **Floor:** Brier of one constant per horizon, the true prevalence of the fold's calibration block.
- **Expected gap:** the average gap over the luck of which breakdowns happened. It is the squared distance between the constant and the true risk.
- Protocol sha256 `7d5134bdae337296`, candidates sha256 `f4371c7bb2f74f68`.

## Common rows of the four presets

| Fold | Horizon | Rows | Machines | True prevalence | Constant | Best Brier | Floor Brier | Gap | Expected gap | Gap, no closure | Expected gap, no closure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 7 | 2,107 | 242 | 0.224 | 0.191 | 0.1719 | 0.1747 | 0.0027 | 0.0061 | 0.0027 | 0.0061 |
| F1 | 14 | 2,107 | 242 | 0.385 | 0.347 | 0.2330 | 0.2384 | 0.0054 | 0.0142 | 0.0054 | 0.0142 |
| F1 | 30 | 2,107 | 242 | 0.645 | 0.614 | 0.2174 | 0.2299 | 0.0126 | 0.0189 | 0.0126 | 0.0189 |
| F2 | 7 | 2,291 | 263 | 0.223 | 0.224 | 0.1677 | 0.1731 | 0.0053 | 0.0056 | 0.0053 | 0.0056 |
| F2 | 14 | 2,291 | 263 | 0.399 | 0.385 | 0.2301 | 0.2399 | 0.0098 | 0.0130 | 0.0098 | 0.0130 |
| F2 | 30 | 2,291 | 263 | 0.644 | 0.645 | 0.2138 | 0.2293 | 0.0155 | 0.0191 | 0.0151 | 0.0180 |
| F3 | 7 | 2,108 | 266 | 0.234 | 0.223 | 0.1739 | 0.1793 | 0.0054 | 0.0056 | 0.0054 | 0.0056 |
| F3 | 14 | 2,108 | 266 | 0.404 | 0.399 | 0.2256 | 0.2408 | 0.0153 | 0.0129 | 0.0153 | 0.0129 |
| F3 | 30 | 2,108 | 266 | 0.658 | 0.644 | 0.2006 | 0.2251 | 0.0246 | 0.0174 | 0.0246 | 0.0174 |
| F4 | 7 | 1,989 | 254 | 0.212 | 0.234 | 0.1544 | 0.1676 | 0.0133 | 0.0119 | 0.0069 | 0.0057 |
| F4 | 14 | 1,989 | 254 | 0.377 | 0.404 | 0.2164 | 0.2356 | 0.0192 | 0.0193 | 0.0144 | 0.0128 |
| F4 | 30 | 1,989 | 254 | 0.662 | 0.658 | 0.2086 | 0.2239 | 0.0153 | 0.0198 | 0.0155 | 0.0173 |
| **Mean** | **7** | | | 0.223 | 0.218 | 0.1670 | 0.1737 | 0.0067 | 0.0073 | 0.0051 | 0.0058 |
| **Mean** | **14** | | | 0.391 | 0.384 | 0.2263 | 0.2387 | 0.0124 | 0.0148 | 0.0112 | 0.0132 |
| **Mean** | **30** | | | 0.652 | 0.640 | 0.2101 | 0.2271 | 0.0170 | 0.0188 | 0.0169 | 0.0179 |

- Mean over horizons and folds: best 0.2011, floor 0.2131, gap 0.0120 (95% interval 0.0093 to 0.0147, 2,000 draws of 279 machines), expected gap 0.0137.

## All machines (rows of the complete preset)

| Fold | Horizon | Rows | Machines | True prevalence | Constant | Best Brier | Floor Brier | Gap | Expected gap | Gap, no closure | Expected gap, no closure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1 | 7 | 2,700 | 300 | 0.224 | 0.195 | 0.1710 | 0.1745 | 0.0034 | 0.0060 | 0.0034 | 0.0060 |
| F1 | 14 | 2,700 | 300 | 0.389 | 0.354 | 0.2317 | 0.2388 | 0.0071 | 0.0137 | 0.0071 | 0.0137 |
| F1 | 30 | 2,700 | 300 | 0.648 | 0.623 | 0.2155 | 0.2287 | 0.0132 | 0.0180 | 0.0132 | 0.0180 |
| F2 | 7 | 2,700 | 300 | 0.221 | 0.224 | 0.1668 | 0.1720 | 0.0052 | 0.0056 | 0.0052 | 0.0056 |
| F2 | 14 | 2,700 | 300 | 0.393 | 0.389 | 0.2286 | 0.2386 | 0.0100 | 0.0129 | 0.0100 | 0.0129 |
| F2 | 30 | 2,700 | 300 | 0.634 | 0.648 | 0.2171 | 0.2321 | 0.0150 | 0.0190 | 0.0137 | 0.0177 |
| F3 | 7 | 2,400 | 300 | 0.233 | 0.221 | 0.1741 | 0.1790 | 0.0050 | 0.0056 | 0.0050 | 0.0056 |
| F3 | 14 | 2,400 | 300 | 0.408 | 0.393 | 0.2282 | 0.2417 | 0.0135 | 0.0127 | 0.0135 | 0.0127 |
| F3 | 30 | 2,400 | 300 | 0.666 | 0.634 | 0.2012 | 0.2235 | 0.0223 | 0.0175 | 0.0223 | 0.0175 |
| F4 | 7 | 2,400 | 300 | 0.210 | 0.233 | 0.1532 | 0.1662 | 0.0130 | 0.0117 | 0.0065 | 0.0056 |
| F4 | 14 | 2,400 | 300 | 0.373 | 0.408 | 0.2157 | 0.2351 | 0.0194 | 0.0194 | 0.0143 | 0.0127 |
| F4 | 30 | 2,400 | 300 | 0.660 | 0.666 | 0.2090 | 0.2244 | 0.0154 | 0.0198 | 0.0140 | 0.0171 |
| **Mean** | **7** | | | 0.222 | 0.218 | 0.1663 | 0.1729 | 0.0067 | 0.0072 | 0.0050 | 0.0057 |
| **Mean** | **14** | | | 0.391 | 0.386 | 0.2260 | 0.2385 | 0.0125 | 0.0147 | 0.0112 | 0.0130 |
| **Mean** | **30** | | | 0.652 | 0.643 | 0.2107 | 0.2272 | 0.0165 | 0.0186 | 0.0158 | 0.0176 |

- Mean over horizons and folds: best 0.2010, floor 0.2129, gap 0.0119 (95% interval 0.0092 to 0.0146, 2,000 draws of 300 machines), expected gap 0.0135.

## Stop rule

Declared before looking: stop if the mean expected gap is below 0.005, or the interval of the gap includes 0. Judged on the common rows: **continue**. Horizons flagged as small: none.
