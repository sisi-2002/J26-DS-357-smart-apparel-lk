# Research data analysis evidence

Exploratory, not factory-validated. This is the evidence plan; numeric outputs are
not generated yet. After manual execution, use
`generated/master_evidence_summary.md` and `generated/execution_status.json`.
Exact technical source locators are in `EVIDENCE_INVENTORY.md` and
`source_locators.json`; keep those provenance appendices separate from report prose.

## 1. Dataset Overview

Original order, marker-run and cutting-lay datasets are available. The profiler
will verify their populated dimensions and identity coverage from pinned workbooks.

## 2. Data Cleaning and Missing Values

Blank layout rows are separate from observations. Missingness is reported without
imputation. Invalid values and IQR outliers are flagged, not deleted.

## 3. Data Integration

Recorded order and marker references connect cutting lays to source records.
Key uniqueness, orphan references and source/master coverage will be checked.

## 4. Data Preprocessing

Training-local numeric imputation/indicators, categorical missing tokens, one-hot
encoding, ElasticNet numeric scaling and encoded-column pruning are implemented.
The coefficient audit will inspect the saved fitted transformation metadata.

## 5. Feature Engineering

The engineering registry contains documented planning formulas and source ancestry.
Source slots are distinct from encoded columns and nonzero coefficients.

## 6. Target Variable Analysis

The target is recorded cutting-lay waste, converted from a fraction to percentage
points once. Independent irrecoverable-waste accounting is unresolved.

## 7. Exploratory Data Analysis

Descriptive relationships will use aligned lay-level values, disclose missingness
and group dependence, and make no causal or correlation-based feature-selection claim.

## 8. ElasticNet Coefficient Audit

Highest priority: read saved alpha, l1_ratio, encoded width, intercept and exact
zero/nonzero coefficients. No model fitting or inference is needed.

## 9. Model Comparison

Use authenticated saved outer-held-out predictions. The final development-refitted
specialists do not have an independent final-model test.

## 10. Complexity-Based Source Sufficiency

Keep development-validation selection separate from outer-held-out evaluation.
Reuse saved grouped-bootstrap bounds and the documented sufficiency margin.
CAD remains an upstream complexity acquisition even for non-CAD predictor sets.

## 11. Limitations and Unverified Claims

Independent archival source, factory extraction, timing, grouping, target accounting
and HPG metric equivalence remain limited. No additional novelty result is implied.

## 12. Recommended Figures and Tables for the Report

Use source profiles, target distribution, integration cardinality/diagram, coefficient
comparison/magnitudes, outer model comparison/error plots and development sufficiency
tables/bounds after execution checks pass.
