# Novelty 2 EXTRA analyses (data 19): POST-HOC / SENSITIVITY

Requested by the user AFTER the locked Novelty-2 results (H1/H2, bins, smoother) were seen, so every analysis here is **post-hoc**; none of it is part of the locked
confirmatory protocol.  The locked files (runs/PROTOCOL_novelty2.md, runs/novelty2_lock.json, runs/new_data_19/artifacts/novelty2/*) are NOT modified: this script only READS
`lay_level.csv` / `style_level.csv` from there and writes to `runs/new_data_19/artifacts/novelty2_extra/`.  Fixed here before running; run once; no uncorrected-multiplicity claims.

Inputs for items 1-4: the locked LOFO (leave-one-family-component-out) predictions/intervals/kNN novelty (4000 lays, 257 styles, 66 family components).
Item 5 refits the same locked model (XGBoost, S6, setting 1, seed 20262019), the same 90% cross-conformal interval and the same kNN novelty, but with **leave-one-style-out** (style_id grouped, 257 folds; inner CV for the interval: 5 style-grouped folds, deterministic greedy).

Every analysis is reported for two weightings and two datasets:
- **style-level (unweighted)**: each of the 257 styles counts once (style MAE = mean |error| of its lays; style coverage = share of its lays inside the interval).
- **lay-level (weighted)**: each style weighted by its number of lays (identical to the pooled lay-level estimate).
- datasets: **LOFO (locked)** and **LOSO (item 5)**.

## 1. Continuous novelty (main extra analysis)
Style-level regression of (a) |error| and (b) coverage on the kNN novelty score, all 257 styles.
- |error|: **linear** (weighted OLS slope, pp per 1 novelty unit; also per 1 SD) and **rank-based** (Spearman-type correlation = weighted Pearson correlation of the style ranks).
- coverage: **logistic** (fractional-logit on the style coverage proportion; slope = log-odds per novelty unit, odds ratio per unit; Newton/IRLS, standardised predictor).
- Inference: **family-component bootstrap** (whole family components resampled, 4000 draws, seed 2026+) percentile 95% CI and two-sided bootstrap p (p = min(1, 2*(min(#<=0, #>=0)+1)/(B+1))); a style-bootstrap CI is given alongside for comparison.  Ranks for the bootstrap are the ranks of the original data (fixed).

## 2. Tertile bins
3 bins of style novelty (tertiles, ~86 styles each): MAE and coverage per bin with family-bootstrap CI, and bin 3 - bin 1 (CI, p).

## 3. Top 20% vs the rest
Styles with novelty >= the 80th percentile of style novelty vs the other 80%: difference (top - rest) in MAE and coverage with CI and p.

## 4. Style-level and lay-level (weighted)
Items 1-3 are run in both weightings (see above) and both datasets; all results are reported, none is selected.

## 5. Leave-one-style-out Novelty 2
Same as the locked Novelty 2 but the test unit is one style and the training set contains the same-family siblings (so novelty is smaller on average).  The locked quintile bins (bin 5 - bin 1 for MAE and coverage) and items 1-3 are repeated on its predictions.

## Rules / limits
- No locked file, data file or result is changed.  All results are reported (not only the favourable ones); everything here is exploratory/post-hoc and uncorrected for multiplicity.
- 257 styles, 66 family components, one CAD file shared by data 15-19, data provenance unverified, the family bootstrap rests on 66 clusters.
