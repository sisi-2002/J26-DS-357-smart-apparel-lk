# Component 3 – Reliability-Aware Predictive Maintenance (rebuild)

Project: J26-DS-357 Smart Apparel LK (SLIIT IT4010). Owner: Component 3 only.
Do not modify Component 1, 2 or 4 code. Shared files (backend/app/main.py,
frontend/src/app/App.tsx, shared layouts) only when a phase explicitly needs it.

## Goal
Predict short-horizon (7/14/30-day) breakdown risk for apparel sewing machines
from maintenance records, study how the amount/quality of record evidence
affects prediction reliability (N2), and support human maintenance review.

## Why we are rebuilding
The PP1 version (git tag `pp1-azure-baseline`) is hard-wired to the synthetic
Microsoft Azure PdM CSVs and 18 Azure-specific features. We are rebuilding
around ONE canonical maintenance-event format so the same pipeline runs on:
1. Azure PdM (public benchmark, secondary)
2. An apparel maintenance simulator (main experiments; parameters from
   published studies + expert elicitation, each parameter source-tagged)
3. Real factory logbook / recording-form data (real-world check)

Reuse, do not reinvent: strict-past feature logic, day-based labels
(a breakdown on days t..t+h-1, i.e. [t, t+h) with t at 00:00),
conditional-hazard composition P14 = P7 + (1-P7)h2, P30 = P14 + (1-P14)h3,
chronological sigmoid calibration (see
research/component3/experimental_multihorizon_v3/methods_v3.py and
research/component3/COMPONENT3_HANDOVER.md). Old code stays in place until the
new pipeline reproduces equivalent results on Azure.

## Non-negotiable rules
- Features at prediction time t use only events strictly before t.
- Splits are chronological. Development uses rolling-origin folds with a purge
  gap. ONE final test period is declared in config before any model runs and is
  evaluated once per study. Never tune on it.
- Preprocessing, resampling, calibration fit only on training/calibration data.
- Simulated data is always labelled simulated (column `data_source`, file
  names, reports). Never present simulated records as factory records.
- Every simulator parameter has a `source` field: paper citation, expert
  interview ID, or `assumption`.
- No invented confidence/reliability percentages. Any reliability output must
  come from an empirical analysis.
- Model explanations are "model-attributed risk drivers", never causal root
  causes.
- Small commits, one logical change each, meaningful messages.
- Write tests alongside code (pytest). Run them before saying something works.

## Phase plan (do ONE phase per session; show plan first)
1. Canonical schema + validator + tests (machines table, events table).
2. Simulator v1 (YAML config, source-tagged parameters, outputs canonical
   records + hidden ground-truth probabilities).
3. Adapters: Azure -> canonical, simulator -> canonical, CSV/logbook -> canonical.
4. Feature + label pipeline on canonical data (weekly landmarks at 00:00, apparel
   features: PM vs breakdown counts, fault repeats, MTTR, downtime, recency).
5. Validation protocol config (rolling-origin folds + locked final test),
   committed before results.
6. Model comparison: prevalence, LR, RF, HGB, XGBoost (+ v3 hazard
   composition) per horizon; KM / Cox PH / RSF for survival. Predeclared
   selection rule: lowest mean Brier across horizons, AP tie-break. Metrics:
   Brier, AP, ROC-AUC, ECE, Top-10 capture, ordering violations; C-index, IBS.
   Paired bootstrap clustered by machine.
7. SHAP risk drivers (+ permutation importance agreement, stability) and N2
   evidence-conditioned recalibration study:
   logit P(y=1) = a + b*logit(p) + c*E + d*E*logit(p), machine-clustered SEs.
8. App update: serve selected model only (remove feature flags), "as of now"
   prediction on uploaded/simulated data, decision states
   (Monitor / Priority Review / Manual Review), risk trend + survival plots.
   Display rules: research/component3/rebuild/protocol/app_display_v1.yaml
   (forecasts for Mondays only; no median of 10 days or less).

## Canonical format (finalised in Phase 1)
Authoritative spec: research/component3/rebuild/SCHEMA.md
(code: research/component3/rebuild/canonical/).
machines: machine_id, machine_type, line_id, criticality, install_date,
          records_start, records_end, hours_per_day, data_source
events:   event_id, machine_id, timestamp, end_time,
          event_type {breakdown, pm, minor_stop}, fault_code, component,
          downtime_min, wait_min, repair_min, data_source
No `repair` type: a repair is a breakdown's end_time. minor_stop is optional
per source. The [records_start, records_end] window defines observation
coverage: no events inside it = observed none; outside it = unknown.
Missing values are allowed and must stay missing (never silently imputed in
the raw tables).

## Record windows are mandatory downstream
Raw tables may leave records_start/records_end blank, but the feature, label
and survival pipelines must refuse to run until every machine has both. Each
adapter sets them:
- Simulator: the simulated period, known exactly.
- Factory logbook: first and last entry for that machine, or the book's date
  range, confirmed with the factory.
- Azure: undecided. In Phase 3, first report the first and last date of each
  Azure file, then choose. Likely one window for all machines, starting when
  every stream is present, with earlier maintenance kept as past history only
  (so months without failure records do not read as "no failures").

## Environment
Windows, CMD. Python per backend/requirements.txt (numpy 2.2.6, pandas 2.3.2,
scikit-learn 1.7.1). New research code under research/component3/rebuild/.
