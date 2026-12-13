# Phase 2 – Apparel Maintenance Simulator: Specification v1

Component 3, J26-DS-357 Smart Apparel LK. Location: `research/component3/rebuild/simulator/`.
Output must pass the Phase 1 canonical validator with `data_source = "simulated"`.

## 0. Purpose and honesty rules

The simulator produces **synthetic** maintenance records for a sewing floor, together
with a **hidden ground truth** (true failure probabilities), so that:

1. the full pipeline (features → models → evaluation) can be developed on apparel-shaped data, and
2. the N2 study can measure exactly how recording quality degrades prediction reliability,
   because the true risk is known.

Rules:
- Every numeric parameter in `config/*.yaml` carries `source:` = a citation key from §9,
  `expert:<interview-id>` (after elicitation), or `assumption`. Values marked `assumption`
  are placeholders until reviewed by the maintenance expert.
- Output files are always labelled simulated (column, file name, run metadata).
- v1 values below are starting points. They are **not** claims about any specific factory.

## 1. Time model

- Daily time step. A day has `operating_hours(machine, date)` (0 on non-working days).
- Calendar: 6 working days/week (Sunday off), configurable factory shutdown periods
  (e.g. 1 week in April, 1 week in December). `source: assumption`.
- Wear accumulates on **operating hours**, not calendar days.
- Event timestamps: a random time inside that day's shift window
  (default 07:30–16:30, plus overtime to 18:30 when hours_per_day > 9).
- Default simulated span: 3 years (configurable) + 1 year burn-in that is simulated but not emitted
  (so machines start in a realistic worn state).

## 2. Fleet

| Parameter | v1 value | Source |
|---|---|---|
| Machines | 300 (configurable) | assumption |
| Lines | 10 lines × ~30 machines | assumption |
| Type mix | single-needle lockstitch 50%, overlock 25%, flatlock/coverstitch 15%, other (bartack, buttonhole, kansai) 10% | assumption; type set from [HAEPRAKHON2012], [SAHAL2019], [SILVA2012] |
| Machine age at sim start | uniform 0–12 years | assumption |
| hours_per_day | normal(mean 9, sd 0.8), clipped 7–11 | assumption |
| Machine "quality" frailty | lognormal, median 1.0, σ = 0.35 (brand/build/condition differences) | assumption; brand effect reported in [MADUSHANI2015] |
| Criticality | high if machine is the only one of its type on its line, or type ∈ {flatlock, other}; medium for overlock; low otherwise | assumption |

## 3. Failure process (major breakdowns = `event_type: breakdown`)

A **breakdown** = a stoppage needing a mechanic and a repair/adjustment/part replacement.
This is the prediction target. Short operator-cleared stops are `minor_stop` (§4).

### 3.1 Failure modes per type

Each machine has several competing failure modes. Each mode m has its own **virtual age** v_m
(operating hours of effective wear).

| Mode (fault_code) | Lockstitch | Overlock | Flatlock | Other | Component |
|---|---|---|---|---|---|
| NEEDLE (breakage, bent, needle bar) | ✓ | ✓ | ✓ | ✓ | needle_bar |
| HOOK_TIMING / LOOPER_TIMING (skipped stitch, timing out) | hook | looper | looper | ✓ | hook_or_looper |
| TENSION (thread breakage, unbalanced stitch) | ✓ | ✓ | ✓ | ✓ | tension_assembly |
| FEED (feed dog, stitch length, staggered stitch) | ✓ | ✓ | ✓ | ✓ | feed_mechanism |
| LUBRICATION (oil leak, insufficient oil) | ✓ | ✓ | ✓ | ✓ | oil_system |
| KNIFE (trimmer / cutter) | – | ✓ | – | ✓ | knife |
| MOTOR_ELECTRICAL (servo, pedal, sensor) | ✓ | ✓ | ✓ | ✓ | motor |
| LOOPER_PLAY / UNEVEN_COVER | – | – | ✓ | – | looper |

Fault vocabulary from [COATS], [SILVA2012] (flatlock abnormalities: looper play, insufficient
oil, oil leak, needle problems; breakdowns: thread slipping, uneven covering, needle breakage).

### 3.2 Hazard per mode

Weibull hazard on virtual age, scaled by covariates:

```
h_m(t) = (k_m / η_m) · (v_m / η_m)^(k_m − 1) · frailty_i · exp(β_age · age_years_i)
daily probability of mode m failing = 1 − exp(−h_m · operating_hours_today)
```

| Parameter | v1 value | Source |
|---|---|---|
| Shape k_m | 1.5 for mechanical wear modes; 1.0 (random) for MOTOR_ELECTRICAL | assumption (k > 1 = wear-out) |
| Scale η_m | chosen so the **fleet breakdown rate** hits the calibration target in §8 (≈ 0.8–1.5 breakdowns per machine per month across all modes) and the mode shares below | calibrated; target is assumption pending expert |
| Mode share of breakdowns (lockstitch) | TENSION 25%, NEEDLE 20%, HOOK_TIMING 20%, FEED 12%, LUBRICATION 10%, MOTOR 8%, other 5% | assumption |
| β_age | ln(1.04) per year (≈ +4% hazard per year of age) | assumption |
| Type multiplier on η | overlock and flatlock 0.85× lockstitch (more complex, fail sooner) | assumption |

### 3.3 Effect of maintenance (imperfect repair, Kijima type I virtual age [KIJIMA1989])

| Action | Effect on virtual age | v1 value | Source |
|---|---|---|---|
| Breakdown repair of mode m (adjustment) | v_m ← (1 − ρ_adj) · v_m | ρ_adj = 0.6 | assumption |
| Breakdown repair with part replaced | v_m ← 0 | probability part replaced: 35% | assumption |
| Mechanic PM | all v_m ← (1 − ρ_pm) · v_m | ρ_pm = 0.3 | assumption |
| Poor repair (repeat-fault risk) | with prob p_bad, ρ for that repair = 0.1 | p_bad = 0.12 | assumption; mechanic experience effect in [MADUSHANI2015] |

### 3.4 Preventive maintenance schedule (`event_type: pm`)

| Parameter | v1 value | Source |
|---|---|---|
| Mechanic PM interval | every 30 working days (per machine, staggered start) | assumption; PM-log practice in [MANGOAPPS] |
| PM compliance | 85% done on time; 10% delayed 1–10 days; 5% skipped | assumption |
| PM duration | lognormal, median 30 min | assumption |
| Daily operator oiling/cleaning | modelled inside the hazard (not logged) | assumption |

## 4. Minor stops (`event_type: minor_stop`)

Short stoppages cleared quickly (thread break, jam, needle change by operator/mechanic).

```
daily minor-stop count ~ Poisson( λ0 · operating_hours · (1 + γ · s_i(t)) )
s_i(t) = normalised sum of virtual ages of TENSION, NEEDLE, HOOK/LOOPER modes
```

| Parameter | v1 value | Source |
|---|---|---|
| λ0 | calibrated so all stops (minor + breakdown) ≈ 12–16 per machine per month | derived from [SAHAL2019], see §8 |
| γ (precursor strength) | 1.0 | assumption — **N2/ablation knob**: γ = 0 means minor stops carry no warning signal |
| Minor-stop duration | lognormal, median 8 min | assumption |
| fault_code | TENSION 50%, NEEDLE 30%, JAM 20% | assumption |

## 5. Repair time and downtime

| Quantity | v1 value | Source |
|---|---|---|
| Waiting for mechanic | lognormal, median 8 min, 90th pct 30 min | assumption |
| Repair time, adjustment | lognormal, median 20 min | assumption |
| Repair time, part replaced | lognormal, median 45 min | assumption |
| Mode multipliers | MOTOR ×2.0, HOOK/LOOPER_TIMING ×1.5, TENSION ×0.7 | assumption |
| downtime_min | waiting + repair; `end_time = timestamp + downtime` | – |
| Calibration check | mean downtime per stop across all stops ≈ 25–31 min | [SAHAL2019] (SN ≈ 31 min, OL ≈ 26 min, derived) |

## 6. Recording process (what gets written down) — the N2 knobs

The simulator first generates **true events**, then a separate recording layer decides what
appears in `events.csv`. Ground truth keeps everything.

| Knob | Meaning | v1 presets: `complete` / `typical` / `poor` | Source |
|---|---|---|---|
| records_start | when logging began per machine | install or sim start / 60% from sim start, 40% staggered start in year 1–2 / 30% from start, 70% staggered | assumption |
| records_end | last logged date | sim end for all (optionally random early end for retired machines) | assumption |
| p_breakdown_unlogged | breakdown happens but is never written down | 0% / 10% / 30% | assumption |
| minor_stop_logging | are minor stops logged at all (factory-level) | yes / yes but 50% of them / no | assumption |
| p_missing_fault_code | fault_code blank | 0% / 15% / 40% | assumption |
| p_missing_downtime | downtime_min and end_time blank | 0% / 20% / 50% | assumption |
| p_missing_component | component blank | 0% / 30% / 60% | assumption |
| p_fault_misclassified | fault_code replaced with a random code | 0% / 5% / 15% | assumption |
| timestamp_rounding | true time / rounded to hour / rounded to day (08:00) | assumption |
| p_pm_unlogged | PM done but not recorded | 0% / 5% / 20% | assumption |

Per-machine heterogeneity: in `typical` and `poor`, each **line** gets its own multiplier
on the missingness probabilities (lognormal σ = 0.4), so recording quality varies across the
floor, which is exactly the variation N2 studies.

## 7. Outputs (one run = one folder)

```
runs/<run_id>/
  machines.csv            canonical machines table, data_source=simulated, with records_start/end
  events.csv              canonical events table (recorded view only)
  ground_truth/
    true_events.csv       every true event incl. unlogged ones, with true fault mode
    true_risk.parquet     machine_id, date, p7_true, p14_true, p30_true (daily)
    machine_latent.csv    frailty, mode scales, line recording multipliers
  config_resolved.yaml    full parameters incl. source tags
  run_meta.json           seed, preset, git commit, simulator version, timestamp, file hashes
  calibration_report.md   §8 targets vs achieved values
```

**True risk definition.** For machine i at date t (start of day, before that day's events):
`p_h_true = 1 − exp(−∫ Σ_m h_m ds)` over the next h days of operating hours, using the
machine's state at t and the PM events actually realised in (t, t+h], assuming no breakdown
occurs in the window (first-event probability). Computed deterministically from the latent
state — no Monte Carlo needed. Labels in later phases use **recorded** events; the true risk is
used only for N2 analysis and simulator checks, never as a model feature.

## 8. Calibration targets and sanity checks (checked automatically every run)

| Check | Target (v1) | Source |
|---|---|---|
| All stops per machine per month (minor + breakdown) | 12–16 | derived from [SAHAL2019]: ~3.9% downtime at ~31 min/stop ⇒ ≈ 0.075 stops per operating hour, assuming downtime % is measured against scheduled hours |
| Breakdowns per machine per month | 0.8–1.5 | assumption — **first question for expert** |
| Mean downtime per stop | 25–31 min | [SAHAL2019] |
| Downtime % of operating time | 3–4.5% | [SAHAL2019] |
| 7-day breakdown prevalence (true events) | 15–35% of machine-days | follows from rate; keeps the 7-day task non-trivial |
| Machines with zero breakdowns in a year | small but > 0 | assumption |
| Fleet-level breakdowns / month for 300 machines | report only (compare with ~790/month across a fleet of unknown size in [HAEPRAKHON2012]) | [HAEPRAKHON2012] |
| Calibration of truth | Monte Carlo check: among machine-days with p7_true in a bin, the realised 7-day breakdown frequency matches the bin mean | internal |

If a target is missed, the run still completes but the report flags it.

## 9. Sources (citation keys used in `source:` fields)

- [SAHAL2019] M. F. Sahal, A. Syakhroni, N. Marlyana, "Sewing machine maintenance using RCM II at PT Apparel One Indonesia", Universitas Islam Sultan Agung. Mar–Oct 2018: SN 9,267 stoppages / 4,794 h / 3.9% downtime; OL 9,800 / 4,209 h / 3.6%. (Confirm exact title/venue/year before citing.)
- [HAEPRAKHON2012] P. Haeprakhon, "Improving the maintenance system of sewing machines in garment factory", M.Eng thesis, Chulalongkorn University, 2012. Lockstitch/overlock/interlock; avg 790.22 breakdowns/month; 194.5 h/month backlog.
- [SILVA2012] S. K. P. N. Silva, "Developing a TPM plan for Flatlock sewing machines: a case study in the apparel industry in Sri Lanka", Prabandhan, 2012.
- [MADUSHANI2015] H. A. C. Madushani, D. M. Jayasena, "Determinants to decrease the effect of machine breakdowns in the apparel industry", ASBIRES 2015.
- [COATS] Coats, "Solving your sewing problems" (fault-type vocabulary).
- [MANGOAPPS] Preventive maintenance log template — industrial sewing machines (record fields).
- [KIJIMA1989] M. Kijima, "Some results for repairable systems with general repair", Journal of Applied Probability, 1989 (virtual-age imperfect repair).

## 10. Implementation notes for Claude Code

- Package `simulator/`: `config.py` (load + validate YAML, reject parameters without `source`),
  `fleet.py`, `calendar.py`, `failure.py` (hazards, virtual age), `maintenance.py` (PM, repairs),
  `minor_stops.py`, `recording.py` (§6 layer), `truth.py` (§7 true risk), `calibrate.py`
  (solve η_m and λ0 for targets), `report.py`, `cli.py`.
- CLI: `python -m simulator.cli --config config/v1.yaml --preset typical --seed 42 --out runs/`.
- Deterministic given seed (numpy `Generator`; separate child streams for failures, recording,
  durations so changing a recording knob does not change the true events). **This is essential
  for N2:** the same true history can be recorded under `complete`, `typical` and `poor`.
- Vectorise across machines per day; 300 machines × 4 years should run in well under a minute.
- No dependency on the old Azure/v3 code.

### Tests
- Same seed ⇒ identical outputs; different preset with same seed ⇒ identical `true_events.csv`.
- `events.csv` + `machines.csv` pass the Phase 1 validator with zero errors.
- No recorded event outside its machine's record window.
- `complete` preset: recorded breakdowns == true breakdowns.
- Increasing `p_breakdown_unlogged` lowers recorded breakdown counts by about that fraction.
- `p_h_true` ∈ [0,1] and p7 ≤ p14 ≤ p30 everywhere.
- Truth calibration Monte Carlo check (§8) within tolerance.
- Every parameter in resolved config has a non-empty `source`.

## 11. Expert review (later)

§2–§6 tables become the questionnaire: for each `assumption` row, show the v1 value and ask
realistic / too high / too low + their own low–typical–high estimate. Update the YAML with
`source: expert:<id>` and keep the change log (git) as evidence.
