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

### 3.3 Effect of maintenance (imperfect repair, Kijima type II virtual age [KIJIMA1989])

The rule `v ← (1 − ρ)·v` reduces the whole accumulated age, which is Kijima type II
(arithmetic reduction of age, ARA∞). Type I would reduce only the age added since the
last repair. v1 of this spec said "type I"; the formula is kept and the label corrected.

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
| records_end | last logged date | sim end for all (optional random early end, used by `factory_like`) | assumption |
| p_breakdown_unlogged | breakdown happens but is never written down | 0% / 10% / 30% | assumption |
| minor_stop_logging | are minor stops logged at all (factory-level) | yes / yes but 50% of them / no | assumption |
| p_missing_fault_code | fault_code blank | 0% / 15% / 40% | assumption |
| p_missing_downtime | downtime_min and end_time blank | 0% / 20% / 50% | assumption |
| p_missing_component | component blank | 0% / 30% / 60% | assumption |
| p_fault_misclassified | fault_code replaced with a random code | 0% / 5% / 15% | assumption |
| timestamp_rounding | true time / rounded to hour / rounded to day (08:00) | assumption |
| p_pm_unlogged | PM done but not recorded | 0% / 5% / 20% | assumption |

**`factory_like` preset** (every value `assumption`). It imitates a garment factory that told
us it keeps no maintenance history, only a machine rent list and a production downtime book.
We have none of their data yet, so this copies the *kind* of record, not their values.

| Knob | `factory_like` |
|---|---|
| records_start (machine brought in) | 30% from sim start, 70% staggered over the first 730 days |
| records_end (rent end) | 25% end early, uniformly, at least 90 days after records_start |
| Breakdowns | logged with `downtime_min` and `wait_min`; 10% never written down |
| PM and minor stops | never logged (`event_types_recorded: [breakdown]` in run_meta.json) |
| fault_code, component blank | 90% each before the line multiplier, about 80% after clipping |
| downtime_min / wait_min blank | 5% / 10%, independently |
| timestamp_rounding | hour |
| Never filled | install_date (rented, true age unknown), line_id, criticality, hours_per_day, end_time, repair_min |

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
    true_risk.csv.gz      machine_id, date, p7_true, p14_true, p30_true (daily; see §12)
    machine_latent.csv    frailty, mode scales, line recording multipliers
  config_resolved.yaml    full parameters incl. source tags
  run_meta.json           seed, preset, git commit, simulator version, timestamp, file hashes
  calibration_report.md   §8 targets vs achieved values
```

**True risk definition.** For machine i at date t (start of day, before that day's events):
`p_h_true = 1 − exp(−∫ Σ_m h_m ds)` over the next h days of operating hours, using the
machine's state at t and the PM events actually realised on days t…t+h−1, assuming no breakdown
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
| Machines with zero breakdowns in a year | small but > 0 (report-only in v1, see §12) | assumption |
| Fleet-level breakdowns / month for 300 machines | report only (compare with ~790/month across a fleet of unknown size in [HAEPRAKHON2012]) | [HAEPRAKHON2012] |
| Calibration of truth | Monte Carlo check: among machine-days with p7_true in a bin, the realised 7-day breakdown frequency matches the bin mean | internal |

If a target is missed, the run still completes but the report flags it.

> **Open question for the expert review: the SAHAL2019 targets conflict.**
> SAHAL2019's stoppages average about 31 min (SN) and 26 min (OL), so they are most
> likely mechanic-attended stops. In this simulator those are breakdowns (0.8–1.5 per
> machine-month). Yet the all-stops target above (12–16) treats the same stoppages as
> covering minor stops too. With minor stops at a median of 8 min (§4), the mean
> downtime per stop over all stops comes out near 12 min and downtime near 1.2%, so the
> 25–31 min and 3–4.5% checks cannot both hold.
>
> Handling in v1:
> - **Hard calibration target:** the breakdown rate only (0.8–1.5 per machine-month).
> - **Soft target:** all stops at 12–16 per machine-month sets λ0, with
>   `source: assumption` (derived from SAHAL2019, interpretation unconfirmed).
> - **Report-only checks:** mean downtime per stop and downtime % of operating time.
>   Each is shown twice, over all stops and over breakdowns only. The breakdown-only
>   figure is the one to compare with SAHAL's 25–31 min.
>
> The expert should confirm what a SAHAL "stoppage" covers and how long an
> operator-cleared stop takes.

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

`python -m simulator.review_pack --config simulator/config/v1_calibrated.yaml --seed 42 --out
simulator/runs` writes the pack: a printable questionnaire, a CSV for the answers, three simulated
machine histories laid out like a downtime book, and interviewer notes.
- The main part has the most important questions for a 30-45 minute interview. The rest of the
  parameters an expert can judge are in the appendix.
- Every `assumption` parameter must have a question or a stated modelling reason
  (`review_questions.py`), or the command fails. Parameters already sourced to an expert drop out.
- The histories show true simulated breakdowns with faults filled in, for machines at the 10th,
  50th and 90th percentile of breakdown count. All files are labelled SIMULATED.

## 12. v1 implementation decisions

These settle points that §1–§8 leave open or get slightly wrong. Values introduced here are
`source: assumption` in `config/v1.yaml` unless stated otherwise.

### Sources
- Allowed `source` forms: a §9 citation key, `expert:<id>`, `assumption`, or
  `calibrated:<param.path>[+<param.path>...]`. The last names the target parameter(s)
  the value was calibrated to, so the targets' own sources carry the evidence. Example:
  `calibrated:calibration_targets.breakdowns_per_machine_month_point+calibration_targets.lockstitch_mode_shares`.
- Every leaf of the config is a `{value, source, note?}` node, including dates, lists
  and preset values. A bare value is rejected.

### Time and calendar
- Emitted period 2023-01-01 to 2025-12-31, burn-in during 2022, and a 30-day tail
  after the end that is simulated for later truth computation but not emitted.
- Shutdowns: 13–19 April and 24–31 December. No other holidays.
- The shift starts at 07:30 and lasts max(9, hours_per_day) hours, so it ends by 18:30.
- The stops-per-month target does not match this calendar exactly:
  0.075 stops/h × about 225 operating h/month ≈ 17. λ0 is calibrated to the midpoint
  of the target (14), and the report also gives stops per operating hour.

### Failure process
- **Exact hazard increment.** The daily cumulative hazard of mode m is the exact
  Weibull increment
  `ΔH_m = frailty · exp(β_age · age) · [((v+Δ)/η)^k − (v/η)^k]`, with Δ = today's
  operating hours. This replaces "hazard at start of day × hours", which gives zero
  risk all day after a part replacement when k > 1. The two agree for small Δ.
- **Competing risks, one breakdown per machine per day.**
  P(breakdown today) = 1 − exp(−Σ_m ΔH_m), and the failing mode is drawn with
  probability ∝ ΔH_m. This matches the §7 first-event truth definition exactly.
- **Mode shares.** The six named lockstitch shares are renormalised to 100%, dropping
  "other 5%", which names no mode. The config keeps the spec's raw values, including
  OTHER = 0.05, and calibration does the renormalising.
- **Mode keys.** Internally the hook/looper timing mode is one mode, `TIMING`. Its
  fault_code is HOOK_TIMING on lockstitch and "other", and LOOPER_TIMING on overlock
  and flatlock.
- **Poor repair** (p_bad, ρ = 0.1) applies to adjustment repairs only. A part
  replacement always sets v_m = 0.
- **Type multipliers on η.** Overlock and flatlock 0.85×, "other" 1.0×.
- **KNIFE and LOOPER_PLAY** use FEED's η.
- **Fault codes.** Type "other" uses the code HOOK_TIMING.
- **Age.** Machine age affects risk only through β_age, not through the starting
  virtual age. This is a deliberate simplification: every machine starts at v = 0.

### Order within a day
1. PM, if done today. Its timestamp falls in the first shift hour.
2. The day's wear: v += operating hours.
3. The breakdown draw, made on that day's ΔH.
4. The repair of the failed mode. The rest of that day is not simulated again.

### Maintenance and durations
- **PM schedule is fixed in advance** and never moved by breakdowns.
  - A staggered start of U{0..29} working days.
  - An interval of 30 working days counted from the *planned* date.
  - Compliance: 85% on time, 10% delayed by U{1..10} working days, 5% skipped.
  - Because the schedule is fixed, "PM events actually realised in the window" is a
    valid assumption for truth.
- **Missing σ.** PM duration, minor-stop duration and both repair times use
  lognormal σ = 0.5. Waiting σ = ln(30/8)/1.2816 ≈ 1.03, from the given median and
  90th percentile.
- **repair_min.**
  - Breakdown: the repair time, not counting waiting.
  - PM: the PM duration.
  - Minor stop: blank.
- **Not modelled.** Minor stops do not change virtual age, and downtime is not
  subtracted from wear hours.

### Minor stops
- s_i(t) = the mean of v_m/η_m over the TENSION, NEEDLE and HOOK/LOOPER modes. It is
  taken at the start of the day, after any PM and before that day's wear.
- Component of a minor stop: TENSION → tension_assembly, NEEDLE → needle_bar,
  JAM → blank, because a jam names no component.

### Burn-in
- Age is measured at the start of the emitted period.
- Machines with age < 1 year are installed during burn-in and start at v = 0 on
  their install date. All others start at v = 0 when burn-in starts.
- `ground_truth/burnin_check.csv` reports the fleet mean of v_m/η_m per mode at
  three points: the start of burn-in, the end of burn-in, and the end of the first
  emitted quarter. It is report-only, with no pass/fail yet.

### Recording layer
- **Record window.** records_start "staggered in year 1–2" means uniform over the
  first 730 days of the emitted period, or over the whole period if it is shorter, so a
  window never starts after it ends. records_end is the end of the emitted period.
  Only `factory_like` ends records early (`p_early_end`).
- **Arrival and rent end only start and stop observation.** The machine runs before and
  after them in the hidden truth, so a rented machine arrives already worn, and departed
  machines are not replaced. The number of machines observed therefore changes over time.
- **Line multiplier.** One lognormal multiplier per line with **mean 1**
  (μ = −σ²/2), not median 1, so the preset value stays the fleet average.
  - It is shared by every `p_*` knob.
  - Results are clipped to [0,1].
  - It is not applied to minor-stop logging or rounding.
- **Rules that keep the output valid.**
  - Rounding is floor-to-the-hour, or 08:00 on the same date.
  - The recorded `end_time` = recorded timestamp + downtime.
  - An event whose end_time would pass records_end keeps its timestamp, with its
    time fields left blank.
  - Events outside the record window are not recorded.
- **`p_missing_downtime`** blanks downtime_min, end_time and repair_min together.
  `p_missing_wait` blanks wait_min on its own.
- **`wait_min`** is recorded under `complete` and `factory_like`. `typical` and `poor` never
  keep it (`fields_not_kept`), because a general log rarely records waiting time. The true
  value stays in `true_events.csv` as `waiting_min`.
- **`pm_logged`** is a switch, not `p_pm_unlogged = 1`: the line multiplier could pull that
  probability below 1 and let some PM through.
- **Fault codes and components.**
  - PM rows have a blank fault_code and component, because they do not apply.
  - The fault and component knobs apply to breakdowns and minor stops only.
  - Misclassification draws a different code valid for that machine type and event
    type, and leaves the component unchanged.
- **Common random numbers.** Each recording decision uses one uniform per true
  event, drawn whatever the preset, and an item is dropped when u < p. Presets are
  therefore nested: every breakdown left unlogged under `typical` is also unlogged
  under `poor`. `factory_like` uses the same random numbers but is a different kind of
  source, so it is not part of the nesting.
- **Whether minor stops are logged** is recorded in `run_meta.json`
  (`recording.minor_stops_logged` and the logged fraction), and
  `recording.event_types_recorded` lists every type the preset logs. The canonical schema
  has no per-source field for it.

### Outputs
- The run folder is `simulated_<config>_<preset>_s<seed>/`, and machine IDs are
  `SIM-0001…`.
- `ground_truth/recording_log.csv` holds the preset-dependent recording outcomes,
  so `true_events.csv` is identical across presets.
- Recorded rows keep the true event_id.
- Truth is written as `true_risk.csv.gz` instead of parquet, which avoids a pyarrow
  dependency.

### True risk
- **Window.** p_h_true for machine i on date t starts at 00:00 of t and covers the days
  t … t+h−1 (h days). In timestamp terms this is [t, t+h) with t = 00:00 of the date.
  Phase 4 uses 00:00 landmarks and labels on the same days. Features use events strictly
  before t, so every event falls on exactly one side. (Earlier versions said (t, t+h],
  which differs only for an event at exactly 00:00.)
- **Computation.** From the state at the start of day t (before that day's PM), the
  engine's own daily steps are replayed with no breakdowns: the realised (fixed) PM,
  then ΔH from the same hazard function with that day's age and hours, then the day's
  wear. p_h = 1 − exp(−ΣΔH).
- **Exactness.** Given no breakdown, the state changes deterministically (minor stops
  do not affect v). So p_h is exactly the engine's probability of at least one breakdown
  in the window. It is not an approximation, and p7 ≤ p14 ≤ p30 holds by construction.
- **Coverage.** Every machine on every emitted day, whatever its record window. The
  file is identical under every preset and is never a model feature.
- `tail_days` must be at least 29, or p30 cannot be computed for the last days.

### Calibration
- **Separate, frozen step.** `python -m simulator.calibrate` reads `config/v1.yaml`
  (the inputs the expert edits) and writes `config/v1_calibrated.yaml`. Runs use the
  calibrated file.
  - Calibrated values get `source: calibrated:<target>[+<target>]`.
  - The procedure settings and the values achieved go in `meta.calibration`.
- **Calibration seed.** Fixed (900001), with a fleet 5× the configured size to reduce
  noise. The CLI refuses a run seed equal to the calibration seed.
- **η (hard target).**
  - The six base modes are solved so that the fleet breakdown rate meets
    `breakdowns_per_machine_month_point` and the lockstitch mode shares match
    `lockstitch_mode_shares`, with OTHER dropped and the rest renormalised.
  - Each update is η_m ← η_m·(observed/target)^(1/k_m), computed on expected counts
    (Σ daily breakdown probabilities). The same random numbers are used in every
    iteration.
  - It stops when the fleet rate is within 0.5% and each share within 0.005, after at
    most 25 iterations. If it does not converge, it fails and writes nothing.
  - KNIFE and LOOPER_PLAY follow FEED through `eta_from`.
- **λ0 (soft target).** Solved after η, in one exact step. The minor-stop rate is
  linear in λ0 and the wear path does not depend on it, so
  λ0 ← λ0·(all_stops_point − breakdown rate) / expected minor stops per machine-month.
- **Target basis.** Targets taken from an expert or a logbook describe *recorded*
  events, not true ones.
  - When expert values arrive, calibration should target the recorded rate under the
    preset matching that factory's record-keeping, not the true rate.
  - `calibrate.py --target-basis true|recorded:<preset>`, default `true`. v1 implements
    only `true`; `recorded:<preset>` is reserved and raises NotImplementedError.
  - The v1 targets are assumptions applied to true events.

### Calibration report and checks
- Each run writes `calibration_report.md`. It is labelled SIMULATED, and marked
  UNCALIBRATED if any η or λ0 is still an assumption.
- A machine-month is the emitted days ÷ 30.4375 for each machine. Operating hours are
  scheduled hours, because downtime is not subtracted.
- **Zero-breakdown machine-years** ("small but > 0" in §8) are report-only. At 10–18
  breakdowns per machine-year, P(0) ≈ e^−12 even for low-frailty machines, so the share
  is effectively 0, and "small" is not defined. This is marked for the expert review.
- **Truth calibration.**
  - Statistical check: for each horizon, machine-days are binned by deciles of p_h. The
    realised frequency of at least one true breakdown in the window must be within 4 SE
    of the bin's mean p_h. Windows overlap, so a bin's effective size is n/h. The
    overall mean of y must also be within 4 SE of the mean of p.
  - Exact check: for windows that contain no breakdown, 1 − exp(−Σ realised daily
    hazard) must equal p_true to about 1e-12.
