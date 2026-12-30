# Protocol: data 21 (family-grouped run), rule-based Specialist vs Global -- POST-HOC / EXPLORATORY

Locked before any number of this analysis was computed. Written 2026-12-29.

## 0. Status and honesty statement
- POST-HOC. The rule below was derived from the confirmatory results C1-C3 of the SAME data (data 21, family-grouped run). A result in its favour is therefore optimistic (circular) and is NOT confirmatory evidence. It is not an independent test of "HIGH band needs a Specialist".
- No model is refitted. The analysis only reads the stored held-out predictions of the finished family-grouped run (runs/new_data_21_family/artifacts/rep0..rep4/outer_*.json). Nothing in that run, in PROTOCOL_data21_family.md or in any earlier locked file is changed.
- It is run ONCE. Whatever the outcome it is reported. No rule, comparator, bootstrap setting or band definition is changed after seeing a result; if an error is found it is logged as an amendment with a new hash.

## 1. Why
The fold-by-fold Specialist (JointSpecialist) chooses among about 30 candidates per band by inner CV; for HIGH the choice is unstable (validation families 16-18 only), which adds selection noise. Question: does a FIXED, simple rule that follows the confirmed C1-C3 findings beat the Global comparator, with less selection noise?

## 2. The rule (fixed)
Held-out prediction of a lay = prediction of the global XGBoost model with the source set below, chosen by the lay's band (the band assigned in that repeat's outer training fold, as in all other analyses):
- LOW    -> GLOBAL/XGBoost/S2  (CAD only)
- MEDIUM -> GLOBAL/XGBoost/S6  (CAD + OPS)
- HIGH   -> GLOBAL/XGBoost/S7  (CAD + ERP + OPS)
Name: RuleSpecialist. These are stored predictions of the finished run (keys GLOBAL/XGBoost/S2, S6, S7).

## 3. Comparisons (fixed)
Primary (same comparator as the original Specialist-vs-Global analysis): GlobalFixed MAE minus RuleSpecialist MAE (positive = RuleSpecialist lower), for overall, LOW, MEDIUM, HIGH.
Secondary (descriptive): GLOBAL/XGBoost/S6 MAE minus RuleSpecialist MAE; and JointSpecialist (the original fold-by-fold Specialist) MAE minus RuleSpecialist MAE, same four rows.
Note: for LOW and MEDIUM the rule uses the same source set as the confirmed per-band findings, so a difference against GLOBAL/XGBoost/S6 in LOW is expected by construction.

## 4. Inference (same as the locked family-grouped analysis)
Estimate = mean over the 5 repeats of the per-repeat MAE difference. 95% CI = family bootstrap, 4000 resamples, seed 2026, ONE shared family resample for all repeats and rows (bootstrap value = mean over repeats on that resample), percentile interval. No multiplicity correction (exploratory, 4 primary rows; Holm over these 4 is also reported for information).

## 5. Reporting rule (fixed in advance)
Report all rows, whatever the direction. Wording: "RuleSpecialist beats GlobalFixed in band X" only when the 95% CI excludes 0 in the favourable direction; otherwise "not established". Because the rule was derived on the same data, any favourable result is stated as post-hoc and optimistic.

## 6. Limitations
Same data as used to derive the rule; 68 families (resample units); 5 repeats share the same lays; 18 styles belong to >1 family (14.4% of test lays have a style also in training); data 21 partly overlaps data 19; environment differs from the original run; not factory-certified.

## 9. Amendment log
None.

### Amendment 1 (before any result was computed or seen)
The first execution of the script stopped with an error (KeyError: 'UNKNOWN') before producing any number: some held-out lays have band UNKNOWN (no complexity band), for which section 2 defines no source set. No result had been computed or seen. Rule added: for a lay with band UNKNOWN the RuleSpecialist prediction is the GlobalFixed prediction of the same lay (the rule is undefined there, so it falls back to the Global comparator). Consequence: UNKNOWN lays add zero difference in the primary comparison and are included only in the 'overall' row; the LOW/MEDIUM/HIGH rows are unaffected. Nothing else changes. First (superseded) protocol hash: 5496043b9f3facf5a70fb1b342d50e8377df8c5eeaafada5b118ff7ad477483a

