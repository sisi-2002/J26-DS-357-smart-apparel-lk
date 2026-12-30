# PROTOCOL: Novelty 3, high-waste tail under-prediction reliability ("new grid")

One protocol for all three datasets (new data 19, 20, 21).  Run order: data 21 first; data 19 and data 20 later, with exactly this
protocol (no change of any definition below between datasets).  Novelty 1 and 2 used the OLD grid; this analysis uses the NEW grid
and is labelled "new grid" everywhere.  Nothing here changes any locked Novelty 1 / Novelty 2 file, any data file, research/, backend/ or frontend/.

After this file is hashed nothing may be changed after seeing any result: no tuning of settings, thresholds, tolerances, grids, seeds
using test results; no model or threshold is dropped from the report; results that miss the success rule are reported plainly.

## 1. Folds
- Outer folds = the Novelty 2 outer folds of that dataset: leave-one-style-family-component-out.  Components = connected components of the
  style-id / style-family graph (runs/family_groups.py `components(style_id, ERP.style_family)`), folds in `sorted(set(component))` order.
  A component's lays are all held out together; every lay is held out exactly once.
- Inner folds (selection only) = the Novelty 2 inner assignment: the outer-training family components are assigned greedily (largest first)
  to 5 inner folds with balanced lay counts (`inner_assignment` of runs/novelty2_style_novelty.py).  Family-component grouping is stricter
  than style grouping (a component contains whole styles), so inner CV is style-grouped.

## 2. Features and base learner
- Source set S7 (all 120 candidate features of the original pipeline: `meta['source_sets']['S7']`), no feature added or removed.
- Preprocessing = the original pipeline's `ExploratoryPreprocessor` (median imputation with indicators for numbers, constant imputation +
  one-hot for text, train-column pruner), fitted on the training lays of the fit only; no scaling for XGBoost.  Predictions are clipped to [0, 100].
- XGBoost 3.x `XGBRegressor`: n_estimators 200, learning_rate 0.05, subsample 1, colsample_bytree 1, tree_method hist, device cpu,
  random_state 20262019, base_score = mean of the fit's training targets (the same for M0, M1, M2), all other parameters library defaults.

## 3. Models (identical features, folds and base learner)
- **M0**: standard squared-error XGBoost (`reg:squarederror`, unweighted).
- **M1 (DenseWeight, Steininger et al. 2021)**: squared error with per-lay sample weights from the training targets of the fit:
  f = Gaussian KDE (scipy `gaussian_kde`, default Scott bandwidth) of the fit's training targets, evaluated at each training target;
  f_n = (f - min f) / (max f - min f); w = max(1 - alpha * f_n, 1e-6); then w is divided by its mean (mean weight 1).
  alpha chosen from {0.5, 1, 2}.
- **M2 (asymmetric squared error, custom objective)**: with r = y - prediction, loss = 0.5 * c * r^2 if r > 0 (prediction below truth)
  and 0.5 * r^2 otherwise; i.e. the loss weight on under-predicted residuals is c itself (c = 2 or 4), NOT c squared.
  gradient wrt prediction = -c * r (r > 0) or -r (r <= 0); hessian = c (r > 0) or 1.  c chosen from {2, 4}.

## 4. Tuning (inner CV only; test data never used for any selection)
- Per model grid: max_depth {3, 5, 7} x min_child_weight {1, 5} x the model's own parameter (M0: none, 6 configs; M1: alpha, 18 configs;
  M2: c, 12 configs).  Grid order = max_depth ascending, then min_child_weight ascending, then the own parameter ascending; ties go to the first config.
- Selection criterion = inner-CV SERA (Ribeiro and Moniz 2020): SERA = integral over t in [0,1] of SER_t, SER_t = sum of squared errors of the
  lays with relevance >= t.  This equals SERA = sum_i phi_i * e_i^2 exactly (computed in that closed form).
- Relevance function, built from training targets only: phi(y) = clip((y - q50) / (q90 - q50), 0, 1), where q50, q90 are the 50th and 90th
  percentiles of the training targets of the fit (one-sided: only high waste is relevant).  For inner CV the quantiles come from the inner-training lays of each
  inner fold and are applied to that inner fold's held-out lays; the inner SERA of a config is the sum over the 5 inner folds.
- The chosen setting of every model in every outer fold is recorded.  Final model = chosen config refit on all outer-training lays.

## 5. Tail definition
- Tail lay = realised waste y > the p-th percentile (numpy linear interpolation) of waste in the TRAINING lays of that outer fold.
- p = 90 is the primary definition; 85 and 95 are sensitivity analyses.  The test lays never set a threshold.
- The training/selection of M0, M1, M2 does not depend on p (selection relevance is anchored at 90 in all cases); p only defines which test lays are tail and the relevance
  anchor of the REPORTED SERA_p: phi_p(y) = clip((y - q50) / (q_p - q50), 0, 1) from the outer-training targets.

## 6. Prediction intervals
- 90% cross-conformal intervals, the Novelty 2 method, separately for every model: absolute residuals of the inner 5-fold out-of-fold predictions
  of the model's CHOSEN config; q = the ceil((n+1) * 0.9)-th smallest of them; interval = prediction +/- q (constant width per outer fold).

## 7. Metrics (per outer fold and pooled over all held-out lays; each for M0, M1, M2 and p in {85, 90, 95})
- tail MAE; tail signed error (mean of prediction - truth over tail lays; negative = under-prediction); under-prediction rate (share of tail lays with prediction < truth);
  severe under-prediction (share of tail lays with truth - prediction > 5 percentage points); SERA_p (sum over the lays of phi_p * e^2, phi_p per fold from that fold's training targets);
  upper-tail 90% interval coverage (share of tail lays whose truth lies inside the model's interval); common-case MAE (lays that are not tail); overall MAE;
  number of tail lays per fold.  A fold with no tail lays has these tail metrics undefined (NaN) and contributes 0 tail lays to the pooled values.

## 8. Inference
- Paired family-level bootstrap on the pooled values: resample the family components (outer folds) with replacement (B = 2000, numpy default_rng seed 2026); for
  every replicate recompute each model's pooled metrics on the same resampled records and the differences M1 - M0 and M2 - M0.
- 95% CI = 2.5th and 97.5th percentile of the replicate differences; the one-sided 95% upper bound = the 95th percentile.
- The differences are reported for tail MAE, tail signed error, under-prediction rate (absolute and relative), severe under-prediction, SERA_p, tail coverage, common-case MAE, overall MAE, for all three p.

## 9. Success rule (decided separately for M1 and M2, 90th-percentile tail, pooled)
M passes only if ALL three hold:
1. the tail under-prediction rate falls by at least 20% relative to M0, i.e. (rate_M - rate_M0) / rate_M0 <= -0.20 (pooled point estimate);
2. paired SERA_90 improves: the 95% CI of SERA_90(M) - SERA_90(M0) excludes zero with an upper bound < 0;
3. the one-sided 95% upper bound of common-case MAE(M) - common-case MAE(M0) is <= 0.25 percentage points.
No retuning, no re-run, no dropping of a model or threshold; a model that fails any condition is reported as "does not meet the rule".

## 10. Interpretation choices fixed here (stated because the task wording leaves them open)
- M2: the loss weight on under-predicted residuals is c itself (2 or 4), not c squared (see the amendment log at the end of this file).
- DenseWeight: Gaussian KDE with scipy default bandwidth, epsilon 1e-6, weights normalised to mean 1 (alpha = 2 therefore gives zero-ish weight to the densest region).
- SERA relevance: one-sided linear ramp between the training median and the training percentile anchor (an automatic boxplot-based relevance function was not used).
- Under-prediction = prediction strictly below truth; severe = shortfall strictly greater than 5 pp; tail = strictly above the threshold.
- Inner CV is family-component grouped (stricter than style grouped).

## 11. Limitations to be stated with every result
Exploratory, not factory-validated; styles/families are few (family components are the independent units); the 85/90/95 tail definitions and M1/M2 settings share one dataset
(data 19, 20, 21 share style ids and markers partly); data provenance unverified; features not factory-certified; the SERA relevance function is a choice of this protocol.

## 12. Amendment log (changes made before any result was seen)
- The first version of this file had SHA-256 `50fd92f0ac1c961872d580a464debb9aeb4af4565622d4636e1e2aee9ae573bd` (locked 2026-12-24 11:11:47) and read the M2 wording
  "residuals multiplied by c" literally (loss weight c^2: 4 or 16).  The data 21 run started with that version (script hash 9684da1e...) at 11:19:08.
- It was REPLACED before any result had been looked at, on the instruction of the person running the study: the loss weight on under-predicted residuals must be c itself
  (c in {2, 4}), not c squared.  The first reading was the assistant's interpretation of ambiguous wording and not what was intended.
- What happened to the first run: both workers were stopped, the folds written so far (two folds, no results viewed, nothing analysed) were deleted, and the data 21 run was restarted from the start
  with this version.  Only M2's loss/gradient/hessian (section 3, section 10, and `asym_objective` in runs/novelty3_tail.py) changed; every other definition, grid, seed, threshold, tolerance and rule is unchanged.
- Hashes of this version are in runs/novelty3_lock.json (protocol hash printed in the chat at the time of the change).
