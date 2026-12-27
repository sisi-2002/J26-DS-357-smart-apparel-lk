"""Write SURVIVAL.md and its three figures from results.json. SIMULATED DATA.

    python -m survival.report --out survival
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from comparison.run import sha256
from reliability.report import interval, md, pct, signed, small_p

from .figures import NAMES, app_examples, forecast_and_observed, gap_curves
from .plan import DIAGNOSTIC, MODELS, REFERENCE, SurvivalError, load_rules

LABEL = {**NAMES, DIAGNOSTIC: "Cox, one model per stage (diagnostic)", "shrunk_rate, corrected": "Shrunk past rate, corrected with the 4-week audit c"}
FEATURES = {"working_days_next_7": "planned working days, next 7 days", "working_days_next_14": "planned working days, next 14 days",
            "working_days_next_30": "planned working days, next 30 days"}


def clean(feature: str) -> str:
    name = feature.split("__")[-1]
    return FEATURES.get(name, name.replace("_", " "))


def points(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f} points"


def score_rows(t: pd.DataFrame, order) -> list[list]:
    t, out = t.set_index("model"), []
    for m in order:
        x = t.loc[m]
        minus = "reference" if m == REFERENCE else f"{signed(x.ibs_minus_reference)} ({interval(x.ibs_low, x.ibs_high)})"
        out.append([f"**{LABEL[m]}**" if m == REFERENCE else LABEL[m], f"{x.ibs:.4f}", minus, f"{x.c:.3f} ({x.c_low:.3f} to {x.c_high:.3f})",
                    f"{x.c_same_week:.3f}", "" if m == REFERENCE else f"{signed(x.c_same_week_minus_reference, 3)} ({interval(x.c_same_week_minus_low, x.c_same_week_minus_high, 3)})"])
    return out


HEAD = ["Model", "IBS", "Minus the shrunk rate (95% interval)", "C-index, all pairs", "C-index, same week", "Minus the shrunk rate, same week"]


def build(r: dict, rules: dict, manifest: dict) -> str:
    T, choice = {k: pd.DataFrame(v) for k, v in r["tables"].items()}, r["choice"]
    if choice["selected"] != REFERENCE or not (choice["show_curve"] and choice["show_median"]):
        raise SurvivalError("the decisions have changed; the text of this report was written for others and must be rewritten")
    cell = rules["selection"]["cell"]
    s, true = T["scores"], T["scores_true"]
    here = (s.preset == cell["preset"]) & (s.feature_set == cell["feature_set"])
    main = s[here & s.calibrated & (s.rows_used == "all")]
    raw, open_ = s[here & ~s.calibrated].set_index("model"), s[here & (s.rows_used != "all")].set_index("model")
    by = main.set_index("model")
    best = main[main.model.isin(["cox", "random_survival_forest"])].sort_values("ibs").iloc[0]
    ref, med, gaps, ph, per = by.loc[REFERENCE], T["medians"], T["gaps"], T["proportional_hazards"], T["per_fold"]
    allm, longer = med.set_index("median_day").loc["all"], med.set_index("median_day").loc["more than 30"]
    few = med.set_index("median_day").loc["1-10"]
    if few.judged:
        raise SurvivalError("medians of 1 to 10 days can now be judged; the text about them must be rewritten")
    failed = ph[(ph.p_adjusted < rules["proportional_hazards"].get("alpha", 0.05)) & (ph.feature != "overall risk score")]
    failed = failed.groupby("feature").agg(folds=("fold", "nunique"), z=("z", "mean")).sort_values(["folds", "z"], ascending=[False, True])
    overall = ph[ph.feature == "overall risk score"]
    settings, edge = T["settings"], T["stronger_cox"]
    cox = [json.loads(x)["alpha"] for x in settings[settings.model == "cox"].settings]
    at_edge = max(g["alpha"] for g in rules["models"]["cox"]["grid"])
    other = s[~here & s.calibrated & (s.rows_used == "all")]
    beats = other[(other.model != REFERENCE) & (other.ibs_minus_reference < -rules["selection"]["min_improvement"]) & (other.ibs_high < 0)]
    lower = other[(other.model != REFERENCE) & (other.ibs_minus_reference < 0)]
    second = [[f"`{p}`", f"`{f}`", *(f"{g.at[m, 'ibs']:.4f}" + ("" if m == REFERENCE else f" ({signed(g.at[m, 'ibs_minus_reference'])})") for m in MODELS)]
              for (p, f), g in ((k, g.set_index("model")) for k, g in other.groupby(["preset", "feature_set"], sort=False))]
    day, dt = T["daily"], T["daily_true"]
    d = day[day.model == REFERENCE].set_index("day")
    worst = d.gap.abs().idxmax()
    t = true[(true.preset == cell["preset"])]
    tt = t.set_index("model").loc["shrunk_rate, corrected"]
    truth = [[f"`{p}`", c.replace("before", "no correction").replace("after", "corrected"), *(signed(g.at[h, "gap"], 3) for h in (7, 14, 21, 30))]
             for (p, c), g in ((k, g.set_index("day")) for k, g in dt.groupby(["preset", "correction"], sort=False))]
    fixed = true[true.model == "shrunk_rate, corrected"]
    all_gaps, types = gaps.set_index("machine_type").loc["all types"], gaps[gaps.machine_type != "all types"]
    ps = choice["per_stage_minus_cox"]
    ex = T["examples"].groupby("example", sort=False).first()
    return f"""# Phase 6b: time to next breakdown

> **SIMULATED DATA** (seed 42, folds F1 to F4). These are not results from a real factory. The final test has not been run and its seeds have not been generated.

Rules, candidates and limits: `protocol/survival_v1.yaml` (sha256 `{rules["sha256"][:16]}`), committed before any result here was computed. Protocol sha256 `{manifest["protocol"][:16]}`. Written by `survival/report.py`.

"Time to next breakdown" is the number of days from a forecast date to the next **recorded** breakdown. It is not remaining useful life: these machines are repaired and keep running.

## Answer

**Neither Cox nor the Random Survival Forest adds anything over the curve the selected model already gives.** The app should use the shrunk-rate curve.

| Question | Result |
|---|---|
| Does any model beat the shrunk-rate curve? (IBS more than {rules["selection"]["min_improvement"]} lower, interval below 0) | **No.** All three others are worse, and every interval lies above 0 |
| May the app show the curve, days 0 to 30? (forecast within {points(rules["app"]["curve"]["max_gap"])} of the observed share on every day) | **Yes.** Largest gap {points(choice["largest_daily_gap"], 1)}, on day {worst} |
| May the app show a median? (within {points(rules["app"]["median"]["overall_within"])} overall and {points(rules["app"]["median"]["every_group_within"])} in every group large enough to judge) | **Yes,** where it falls within 30 days: {pct(allm.rows / (allm.rows + longer.rows))} of machine-weeks. Medians of 10 days or less were too rare to check |
| Are hazard ratios constant over the 30 days? | **No** for the planned working days, but it makes no practical difference |

- The better of the two survival models is {LABEL[best.model]}. Its IBS is {best.ibs:.4f} against {ref.ibs:.4f} for the shrunk rate: {signed(best.ibs_minus_reference)} ({interval(best.ibs_low, best.ibs_high)}).
- The shrunk rate also ranks machines at least as well: C-index {ref.c_same_week:.3f} among machines of the same week, against {best.c_same_week:.3f}.
- **All C-indices are low.** 0.5 is a coin toss. Past breakdowns say something about which machine fails next, but not much.
- **This was expected.** Phase 6a had already shown the shrunk rate ahead of logistic regression and Random Forest on the same rows, so the rule was not written blind.

## Main comparison

`{cell["preset"]}` with `{cell["feature_set"]}`, recorded labels, calibrated: {int(ref["rows"]):,} machine-weeks, {int(ref.breakdowns_by_day_30):,} with a recorded breakdown within 30 days.

{md(HEAD, score_rows(main, (*MODELS, DIAGNOSTIC)))}

- **IBS** (integrated Brier score) is the average squared error of the curve over days 1 to 30. Lower is better.
- **C-index** is the share of pairs in which the machine with the higher forecast risk breaks down first. The same-week version is the choice a maintenance team makes.
- Intervals come from {rules["metrics"]["uncertainty"]["draws"]:,} draws of whole machines. Models are not refitted, so the intervals are a little too narrow.

![Forecast and observed curves](figure1_forecast_and_observed.png)

*Figure 1. SIMULATED. Machine-weeks in four equal groups by each model's own 30-day risk. Flat parts are Sundays, when the factory is closed. Kaplan-Meier has only one curve per machine type and fold, so its groups cut through ties and their order means little.*

| Fold | {" | ".join(LABEL[m] for m in MODELS)} |
|---|{"---|" * len(MODELS)}
{chr(10).join("| " + f + " | " + " | ".join(f"{per[(per.fold == f) & (per.model == m)].ibs.iloc[0]:.4f}" for m in MODELS) + " |" for f in sorted(per.fold.unique()))}

### Does the answer hold elsewhere?

- **Without calibration:** the shrunk rate still has the lowest IBS ({raw.at[REFERENCE, "ibs"]:.4f}; Cox {raw.at["cox", "ibs"]:.4f}, Random Survival Forest {raw.at["random_survival_forest", "ibs"]:.4f}).
- **Without windows that contain a factory closure:** the same ({open_.at[REFERENCE, "ibs"]:.4f}; {open_.at["cox", "ibs"]:.4f} and {open_.at["random_survival_forest", "ibs"]:.4f}).
- **Other records and more features** (difference from the shrunk rate in brackets):

{md(["Records", "Features", *(LABEL[m] for m in MODELS)], second)}

{"No model passes the rule in any of these cells." if beats.empty else "**A model would pass the rule in: " + "; ".join(f"`{x.preset}` with `{x.feature_set}` ({LABEL[x.model]})" for x in beats.itertuples()) + ".** These cells are secondary and do not change the selection."}{" No other model has a lower IBS anywhere, not even with the extra records in `full`." if lower.empty else " Lower IBS than the shrunk rate, but not by the rule: " + "; ".join(f"`{x.preset}` with `{x.feature_set}` ({LABEL[x.model]}, {signed(x.ibs_minus_reference)})" for x in lower.itertuples() if x.Index not in beats.index) + "." if len(lower) > len(beats) else ""}

- **A stronger Cox penalty** (added after the results as a check, not a new candidate). Cox chose the strongest penalty in the grid, {at_edge:,}, in {sum(a == at_edge for a in cox)} of 4 folds, so an even stronger one might have done better. It {"does not change the answer" if (edge.ibs_minus_reference > -rules["selection"]["min_improvement"]).all() else "**could change the answer**"}: {"; ".join(f"penalty {int(x.alpha):,}: {signed(x.ibs_minus_reference)} ({interval(x.ibs_low, x.ibs_high)})" for x in edge.itertuples())}.{" Both are worse than the penalty that was chosen." if (edge.ibs > by.at["cox", "ibs"]).all() else ""}

## Proportional hazards

Cox assumes that a feature changes the risk by the same factor on every day. The test is run per feature and fold, clustered by machine and Holm-adjusted.

{md(["Feature", "Folds that fail", "Direction"], [[clean(f), f"{int(x.folds)} of 4", "effect shrinks with the days ahead" if x.z < 0 else "effect grows with the days ahead"] for f, x in failed.iterrows()])}

- **This failure was expected.** A closure in the first week removes all risk in that week and says little about week four. A constant factor cannot express that.
- **The overall risk score passes** in all folds (smallest p before adjustment {small_p(overall.p_value.min())}).
- **It makes no practical difference.** Three separate Cox models, one per stage, change the IBS by {signed(ps["difference"], 5)} ({interval(ps["low"], ps["high"], 5)}). The limit for "matters" was 0.001. This version would not beat the shrunk rate either.

## What the app may show

![App curves](figure2_app_curves.png)

*Figure 2. SIMULATED. Machines with the highest, upper-quartile, median and lowest 30-day risk in the week of {ex.landmark.iloc[0]}. The median of the highest-risk machine is in the range that could not be checked.*

**The curve, days 0 to 30.** It passes exactly through the 7, 14 and 30-day risks, so the app cannot contradict itself. Between them, the risk is spread over the planned working days. On average, the forecast is within {points(d.gap.abs().max(), 1)} of the observed share on every day.

**The median,** the day by which about half of the machines with this record have a recorded breakdown:

{md(["Predicted median", "Machine-weeks", "Machines", "Forecast share by that day", "Observed share", "Result"],
    [[f"day {x.median_day}" if x.median_day not in ("all", "more than 30") else {"all": "**all within 30 days**", "more than 30": "more than 30 days (share by day 30)"}[x.median_day],
      f"{x.rows:,}", x.machines, pct(x.forecast, 1), pct(x.observed, 1), {True: "Pass", False: "**Fail**"}.get(x.ok, "") if x.judged else ("too few to judge" if x.median_day != "more than 30" else "")] for x in med.itertuples()])}

**Medians of 10 days or less are not confirmed:** they come from {int(few.machines)} machines and {int(few["rows"])} machine-weeks, with {pct(few.observed)} observed against {pct(few.forecast)} forecast. The committed rule still allows them, because groups this small are not judged.

Rules for the app:

- Say "about half of machines with this record have a breakdown recorded within N days". **It is not a date to plan around:** the other half run longer.
- Where the 30-day risk is below 50%, say "more than 30 days". Never draw or quote anything beyond day 30.
- Say "recorded breakdown". The curve is too optimistic when breakdowns go unlogged (next section).
- **Forecast on Mondays, or check first.** Every forecast date here is a Monday. The shrunk-rate curve uses the planned calendar, so it should carry over to other weekdays, but that has not been tested.
- The app needs the factory's planned closure dates. Without them, `breakdown_only_nocal` applies, and its curve was not studied here.

## Unlogged breakdowns

On true labels, the curve is too optimistic. The Phase 7a correction, `S(t)^(1/c)` with c from a 4-week audit, repairs most of it. Forecast minus true share with a breakdown:

{md(["Records", "Curve", "Day 7", "Day 14", "Day 21", "Day 30"], truth)}

- For `{cell["preset"]}`, the correction changes the IBS on true labels by {signed(tt.ibs_minus_reference)} ({interval(tt.ibs_low, tt.ibs_high)}).{" It lowers the IBS for " + ", ".join(f"`{x.preset}`" for x in fixed.itertuples() if x.ibs_high < 0) + "." if (fixed.ibs_high < 0).any() else ""}
- The model ranking is the same on true labels: shrunk rate {t.set_index("model").at[REFERENCE, "ibs"]:.4f}, Cox {t.set_index("model").at["cox", "ibs"]:.4f}, Random Survival Forest {t.set_index("model").at["random_survival_forest", "ibs"]:.4f}, Kaplan-Meier {t.set_index("model").at["kaplan_meier", "ibs"]:.4f}.
- `complete` misses nothing, so its audit gives c = 1 and nothing changes.
- This is a best case: the simulator misses breakdowns at random. Only correct with c from an audit.

## From one breakdown to the next, by machine type

**Descriptive only.** Not used for selection, tuning or the app's forecasts. `{cell["preset"]}` records, events before 2025-07-01.

{md(["Machine type", "Machines", "Gaps", "Censored", "Median gap (95% interval)", "Still running after 30 days", "after 90 days", "after 180 days"],
    [[x.machine_type, x.machines, f"{x.gaps:,}", f"{x.censored} ({pct(x.censored_share, 1)})", f"{x.median} days ({x.median_low} to {x.median_high})", pct(x.s_30), pct(x.s_90, 1), pct(x.s_180, 1)]
     for x in pd.concat([types, gaps[gaps.machine_type == "all types"]]).itertuples()])}

![Gaps by machine type](figure3_gaps_by_type.png)

*Figure 3. SIMULATED. Kaplan-Meier curves of the gap from one recorded breakdown to the next, up to 180 days.*

- **Unlogged breakdowns make the gaps look longer.** Two real gaps with a missing entry between them read as one long gap.
- **Censored:** {int(all_gaps.censored):,} of {int(all_gaps.gaps):,} gaps. Each machine's last gap ends without a breakdown, at its record end or on 2025-06-30, whichever is earlier.
- **Left out:** the time before a machine's first recorded breakdown, because nobody knows when that gap began.{f" {int(all_gaps.machines_without_breakdown)} machines have no recorded breakdown and so no gap." if all_gaps.machines_without_breakdown else " Every machine has at least one recorded breakdown."}
- Machines that break down often contribute more gaps. The curve describes gaps, not machines, and looks shorter than the experience of a typical machine.
- Intervals come from draws of whole machines, because one machine has many gaps.
- Gaps are in calendar days, start to start, Sundays and closures included.

## Limits

- **Censoring was not really tested.** Every row used has at least 30 days of follow-up, so nothing is censored before day 30. Up to there, Kaplan-Meier is a simple share. Real factory records with short histories will need the censoring.
- **30 days is the longest supported horizon.** Each three-month block has about 9 weekly dates with 30 days of follow-up, but only 4 or 5 with 60.
- **One simulated factory.** The simulator gives each machine a lasting hidden quality and a rate per type, which is close to what the shrunk rate assumes. This data may favour it.
- Weekly windows overlap, so the number of machines, not rows, is the real sample size.
- These folds were also used to choose the model in Phase 6a.
- scikit-survival {manifest["environment"]["scikit-survival"]} was installed without `ecos`, `osqp` and `numexpr`, which only its unused SVM code needs. No pinned version changed. Its licence is GPL-3, so it should not become a backend dependency without a decision. The shrunk-rate curve does not need it.
- To keep the forest fast, its numeric features are grouped into at most 64 levels, as declared.
- Files: `numbers.csv` (every number), `results.json`, `manifest.json` (hashes and package versions), and the figures as PNG and PDF.
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m survival.report", description="SURVIVAL.md and its figures (SIMULATED).")
    ap.add_argument("--out", required=True, type=Path, help="folder with results.json and manifest.json")
    args = ap.parse_args(argv)
    try:
        manifest, rules = json.loads((args.out / "manifest.json").read_text(encoding="utf-8")), load_rules()
        if manifest["results"] != sha256(args.out / "results.json") or manifest["rules"] != rules["sha256"]:
            raise SurvivalError("results.json does not match its manifest or the committed rules; run survival.evaluate again")
        r = json.loads((args.out / "results.json").read_text(encoding="utf-8"))
        text = build(r, rules, manifest)
    except (SurvivalError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    T = {k: pd.DataFrame(v) for k, v in r["tables"].items()}
    forecast_and_observed(T["risk_groups"], args.out)
    app_examples(T["examples"], args.out, r["choice"]["show_median"])
    gap_curves(T["gap_curves"], T["gaps"], args.out)
    (args.out / "SURVIVAL.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {args.out / 'SURVIVAL.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
