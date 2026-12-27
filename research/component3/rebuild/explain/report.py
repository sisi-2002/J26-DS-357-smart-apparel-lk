"""Write EXPLANATIONS.md and its figure from results.json. SIMULATED DATA.

    python -m explain.report --out explain
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from comparison.run import sha256
from reliability.report import md, pct

from .figures import explanations
from .plan import LEARNED, MODELS, SELECTED, ExplainError, load_rules

NAMES = {"shrunk_rate": "Shrunk past rate (selected)", "logistic_regression": "Logistic regression", "xgboost": "XGBoost"}
GROUP_NAMES = {"record": "Own record", "type": "Machine type", "calendar": "Planned working days"}
ORDER = ("record", "type", "calendar")


def points(x: float, digits: int = 1) -> str:
    return f"{round(100 * x, digits) + 0.0:+.{digits}f}"


def all_pass(checks: dict) -> bool:
    return all([checks["adds_up"]["passes"], checks["models_agree"]["passes"], all(x["passes"] for x in checks["permutation_agrees"].values()),
                all(checks["stable_folds"].values()), all(x["draws"] and x["refits"] for x in checks["stable_machines"].values()),
                checks["stable_refit"]["passes"], all(v == "follows" for v in checks["truth"].values()), checks["wording"]["passes"]])


def share(x) -> str:
    return f"{pct(x.share)} ({pct(x.low)} to {pct(x.high)})"


def build(r: dict, rules: dict, manifest: dict) -> str:
    T, c = {k: pd.DataFrame(v) for k, v in r["tables"].items()}, r["checks"]
    if not all_pass(c):
        raise ExplainError("a check has changed its result; the text of this report was written for others and must be rewritten")
    imp, st, truth = T["importance"], T["stability"], T["truth"]
    mean = imp[imp.fold == "mean"].set_index(["weeks", "model", "stage", "group"])["value"]
    stages = list(dict.fromkeys(imp.stage))
    flips = [s for s in stages if mean["all", SELECTED, s, "calendar"] > mean["all", SELECTED, s, "record"]]
    if flips != stages[:2] or any(mean["all", m, s, "record"] < max(mean["all", m, s, g] for g in ORDER) for m in LEARNED for s in stages):
        raise ExplainError("the result with closure weeks has changed; the text about it must be rewritten")
    perm = T["permutation"]
    perm = perm[perm.fold == "mean"].set_index(["weeks", "model", "horizon", "group"])["value"]
    size = T["contribution_size"].set_index(["horizon", "group"])
    lv = T["levels"].set_index("horizon")
    comp = T["comparison_machine"].groupby("horizon")[["comparison", "mean_forecast"]].agg(["min", "max", "mean"])
    after = T["driver_after_refit"]
    pooled, f3 = after[after.fold == "pooled"].set_index("horizon"), after[after.fold == "F3"].set_index("horizon")
    det, cor = T["learned_details"], T["record_correlation"]
    q = truth[truth.truth == "quality"].set_index("days")
    risk = {h: truth[truth.truth == f"true {h}-day risk"].set_index("days") for h in (7, 14, 30)}
    bins = [b for b in q.index if b != "all"]
    slope = T["size_slope"].set_index("truth")
    if not ((slope.low <= 1) & (slope.high >= 1)).all():
        raise ExplainError("a slope no longer includes 1; the text about the size must be rewritten")
    cases, drivers = T["cases"].set_index(["horizon", "case"])["rows"], T["drivers"]
    ex = T["examples"].set_index("example")
    d30 = drivers[drivers.horizon == 30]
    named = d30[d30.driver != "none named"]
    rows = c["adds_up"]["rows"]
    young = cases[30, "little history"]
    both = cases[30, "little history, own record named as driver"]
    record_part = det.assign(part=det.downtime_and_wait / det.record).groupby("model").part.agg(["min", "max"])
    return f"""# Phase 7b: what drives each forecast

> **SIMULATED DATA** (seed 42, folds F1 to F4). These are not results from a real factory. The final test has not been run and its seeds have not been generated.

Rules and limits: `protocol/explanations_v1.yaml` (sha256 `{rules["sha256"][:16]}`), committed before any explanation was computed. Protocol sha256 `{manifest["protocol"][:16]}`. Written by `explain/report.py`. Records `factory_like`, features `breakdown_only`.

A **risk driver** is what moves the model's forecast. It is not the reason a machine breaks down.

## Results against the declared limits

| Check | Result |
|---|---|
| 1. Contributions add up to the calibrated forecast (within 1e-9) | **Pass.** Largest error {c["adds_up"]["largest_error"]:.0e} in {c["adds_up"]["values"]:,} forecasts |
| 2. The three models agree on the largest group | **Pass:** own record, on weeks without a closure. **With closure weeks they would not agree** (see part 2) |
| 2. Contributions and permutation importance agree | **Pass** for all three models |
| 2. Own record stays above type in all 4 folds | **Pass** for all three models |
| 2. The same for resampled machines and refitted models (at least 95%) | **Pass.** The lowest share is {pct(min(st.draws_same.min(), st.refits_same.min()))} |
| 2. The named driver survives a refit (at least 90%) | **Pass.** {pct(c["stable_refit"]["lowest"], 1)} at the lowest horizon, but only {pct(f3.same_driver.min(), 1)} in fold F3 |
| 3. Own record follows hidden quality and true risk (interval above 60%) | **Pass** overall. **Weak or absent with short records** |
| 4. Every sentence agrees with the numbers | **Pass** for all {c["wording"]["sentences"]:,} sentences |

**In short:** the machine's own record is the main driver in all three models. The explanation can be trusted most for machines with more than a year of records. With 90 days or less, it says little about a machine's true 7 and 14-day risk.

![Explanations](figure1_explanations.png)

*Figure 1. SIMULATED. A: contributions for five machines chosen by rule. B: importance of each group, weeks without a closure, mean of the three stages. C: how often the own-record contribution puts two machines of the same type and week in the right order, with 95% intervals.*

## 1. The selected model, explained exactly

The forecast is split over three groups with exact Shapley values, using all 8 combinations. The machine is compared with an **average machine in a normal week**: average type, 6, 12 and 26 planned working days, and as many breakdowns as average for the same days observed.

- **Forecast = average machine + type + own record + planned working days.**
- The split follows the model's own weights. The own record counts for days / (days + k), the type for the rest. A machine without records gets exactly 0 from "own record", an unknown type exactly 0 from "type".
- **The choice of average machine changes the split, not the forecast.** Comparing with an empty record would credit the type for part of what the model takes from the machine's own record.

Average size of each contribution, in points of probability, and the full range:

{md(["Group", "7 days", "14 days", "30 days"], [[GROUP_NAMES[g], *(f"{100 * size.at[(h, g), 'mean_absolute']:.1f} ({points(size.at[(h, g), 'lowest'])} to {points(size.at[(h, g), 'highest'])})" for h in (7, 14, 30))] for g in ORDER])}

**The average machine is not the middle machine.** Its 30-day risk is {pct(comp.at[30, ("comparison", "min")])} to {pct(comp.at[30, ("comparison", "max")])} depending on the fold, a little above the mean forecast. So more machine-weeks read "lower" than "higher":

{md(["Horizon", "Higher than average", "About average (within 2 points)", "Lower than average"], [[f"{h} days", pct(lv.at[h, "higher"]), pct(lv.at[h, "about"]), pct(lv.at[h, "lower"])] for h in (7, 14, 30)])}

## 2. Comparison with logistic regression and XGBoost

SHAP values add up on log-odds, for days 1-7, 8-14 and 15-30 separately. They cannot be added up into p14 or p30, so all three models are compared on that scale, against the average training week. Weeks without a closure:

{md(["Model", "Stage", *(GROUP_NAMES[g] for g in ORDER), "Same order in"], [[NAMES[x.model], x.stage, *(f"{mean['open', x.model, x.stage, g]:.3f}" for g in ORDER), f"{x.folds_same} of 4 folds, {pct(x.draws_same)} of draws, {pct(x.refits_same)} of refits"] for x in st.itertuples()])}

**The closure weeks matter for this result.** They were left out by a rule set beforehand, because a fully closed week has a risk of 0, which is minus infinity in log-odds. With them, planned working days become the largest group of the selected model for {" and ".join(flips)} ({mean["all", SELECTED, flips[0], "calendar"]:.2f} against {mean["all", SELECTED, flips[0], "record"]:.2f} for {flips[0]}), but not for the other two models. In points of probability (part 1, all weeks), own record is the largest at every horizon.

Permutation importance: rise in the Brier score, times 10,000, when a group is shuffled between machine-weeks. Weeks without a closure, all weeks in brackets:

{md(["Model", "Horizon", *(GROUP_NAMES[g] for g in ORDER)], [[NAMES[m], f"{h} days", *(f"{1e4 * perm['open', m, h, g]:.1f} ({1e4 * perm['all', m, h, g]:.1f})" for g in ORDER)] for m in MODELS for h in (7, 14, 30)])}

- **Planned working days cannot be ranked against the other groups.** They are the same for every machine in a week, so they move the level of all forecasts and never the order of machines. F1 has no closure weeks.
- **The models largely agree on which machines' records raise the risk.** The own-record contributions of two models have a rank correlation of {cor.spearman.min():.2f} to {cor.spearman.max():.2f}.
- **The groups do not match exactly.** For the learned models, "own record" also holds recent counts, downtime and waiting time. The last two have an average contribution of {pct(record_part.at["logistic_regression", "min"])} to {pct(record_part.at["logistic_regression", "max"])} of the size of the whole group for logistic regression, and {pct(record_part.at["xgboost", "min"])} to {pct(record_part.at["xgboost", "max"])} for XGBoost.
- **XGBoost mixes groups a little:** {pct(det[det.model == "xgboost"].between_groups.min())} to {pct(det[det.model == "xgboost"].between_groups.max())} of its SHAP total comes from effects between groups. SHAP splits these evenly.

**After a refit.** The app will refit the model from time to time. Where a sentence names a driver, the model of the fold before names the same one for {pct(pooled.same_driver.min(), 1)} to {pct(pooled.same_driver.max(), 1)} of machine-weeks. F3 is the weak spot ({pct(f3.same_driver.min(), 1)} to {pct(f3.same_driver.max(), 1)}): there, k doubles from 180 to 365, so every forecast leans more on the type.

## 3. Check against the hidden truth

**A real factory cannot do this check.** Two machines of the same type in the same week are compared: does the one with the higher own-record contribution also have the worse hidden quality, or the higher true risk? 50% is a coin toss. "Follows" needs a 95% interval entirely above 60%, "weakly" above 50%.

{md(["Days observed", "Machine-weeks", "Machines", "Hidden quality", "Verdict", "True 7-day risk", "Verdict", "True 30-day risk", "Verdict"],
    [[b if b != "all" else "**all**", f"{q.at[b, 'rows']:,}", q.at[b, "machines"], share(q.loc[b]), q.at[b, "verdict"], share(risk[7].loc[b]), risk[7].at[b, "verdict"], share(risk[30].loc[b]), risk[30].at[b, "verdict"]] for b in ("all", *bins)])}

- **The explanation follows the truth better with more history.** The share of pairs in the right order rises from {pct(q.at[bins[0], "share"])} to {pct(q.at[bins[-1], "share"])} for hidden quality.
- **With 90 days or less, the own-record contribution does not follow the true 7 or 14-day risk.** For 14 days, {share(risk[14].loc[bins[0]])} of pairs are in the right order. This supports telling the reader when a forecast is mostly based on an average.
- **The size is about right.** One point more contribution goes with {slope.at["true 7-day risk", "slope"]:.2f}, {slope.at["true 14-day risk", "slope"]:.2f} and {slope.at["true 30-day risk", "slope"]:.2f} points more true risk for 7, 14 and 30 days (all three intervals include 1).
- **Partly built in.** The simulator gives every machine a lasting hidden quality, which is what the shrunk rate assumes. A pass here does not show that this works in a factory.

## 4. Plain wording for the app

One or two sentences from a fixed template (`explain/wording.py`), chosen by rule:

{md(["Case", "Horizon", "Forecast (average machine)", "Sentence"], [[k, f"{x.horizon} days", f"{pct(x.risk)} ({pct(x.comparison)})", x.text] for k, x in ex.iterrows()])}

- **About average** means within 2 points of the average machine. No driver is named then.
- **The driver** is the group with the largest contribution in the direction of the difference. Of the 30-day sentences that name one, {pct(named[named.driver == "record"].rows.sum() / named.rows.sum())} name the own record, {pct(named[named.driver == "type"].rows.sum() / named.rows.sum())} the type and {pct(named[named.driver == "calendar"].rows.sum() / named.rows.sum())} planned working days.
- **Little history** (own record weighs less than half): {young:,} of {rows:,} machine-weeks. In {both:,} of these, the sentence names the own record as the main driver **and** says that the average for its type still counts for more. Both are true: the forecast starts from the average, and the few records explain the largest part of the difference from it. Test this wording with maintenance staff.
- **This wording was changed after the results.** The second sentence for little history first read "With 150 days of records, this is still mostly based on the average for its type", which could sound as if it contradicted the first. The Component 3 owner replaced it after reading the results. **No number changed:** forecasts, contributions, limits, and the rule for when the sentence appears are the same. All sentences were generated and checked again.
- **Never "because" or "cause".** The template says "risk driver" only.
- **New machine:** only {cases[30, "new machine"]} machine-weeks here. **Unknown type:** none here, so it was only tested on made-up cases.

## Display rules recorded for the app

In `protocol/app_display_v1.yaml`. They change no model and leave `survival_v1.yaml` as it is:

- **No median of 10 days or less.** Show the 7, 14 and 30-day risks and say there is too little evidence for a median. The curve is hidden too, because the median can be read from it.
- **Forecast dates are Mondays only.** The app uses the latest Monday, shows that date, and says that later events are not included yet.

## Limits

- **One simulated factory.** The same frozen analysis should be repeated on the reserved seeds in the final evaluation.
- **Not blind:** Phase 6b had shown that machine type alone ranks machines worse than the full model, so own record was expected to come out on top.
- **Explanations inherit the model's weakness.** The model separates machines only modestly (C-index 0.58 in Phase 6b). An exact explanation of a modest forecast is still a modest forecast.
- **Unlogged breakdowns are not visible.** "Recorded breakdowns" may be fewer than the real ones.
- Weekly windows overlap, so the number of machines, not rows, is the real sample size. Intervals resample whole machines and do not refit the model.
- `shap` {manifest["environment"]["shap"]} works with the pinned versions. For XGBoost it returns the same values as XGBoost's built-in contributions, so the two are not independent.
- Files: `numbers.csv` (every number), `results.json`, `manifest.json` (hashes and package versions), and the figure as PNG and PDF.
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m explain.report", description="EXPLANATIONS.md and its figure (SIMULATED).")
    ap.add_argument("--out", required=True, type=Path, help="folder with results.json and manifest.json")
    args = ap.parse_args(argv)
    try:
        manifest, rules = json.loads((args.out / "manifest.json").read_text(encoding="utf-8")), load_rules()
        if manifest["results"] != sha256(args.out / "results.json") or manifest["rules"] != rules["sha256"]:
            raise ExplainError("results.json does not match its manifest or the committed rules; run explain.run again")
        r = json.loads((args.out / "results.json").read_text(encoding="utf-8"))
        text = build(r, rules, manifest)
    except (ExplainError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    T = {k: pd.DataFrame(v) for k, v in r["tables"].items()}
    explanations(T["examples"], T["importance"], T["truth"], args.out)
    (args.out / "EXPLANATIONS.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {args.out / 'EXPLANATIONS.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
