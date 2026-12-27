"""Write RELIABILITY.md and its two figures from results.json. SIMULATED DATA.

    python -m reliability.report --out reliability
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from comparison.run import sha256
from dataset.protocol import HORIZONS

from .figures import calibration_curves, range_width
from .plan import PlanError, load_plan

PRESETS = ("typical", "poor", "factory_like")
YES = {True: "Pass", False: "**Fail**"}


def md(head: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows])


def pct(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def small_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def signed(x: float, digits: int = 4) -> str:
    return f"{round(x, digits) + 0.0:+.{digits}f}"


def interval(low: float, high: float, digits: int = 4) -> str:
    return f"{signed(low, digits)} to {signed(high, digits)}"


def part_a(r: dict, T: dict) -> str:
    c, own = T["A_coverage"], T["A_own_share"]
    tuned = c[c.k == "tuned for Brier"]
    get = lambda d, p, s, days="all": d[(d.preset == p) & (d.correction == s) & (d.days == days)].set_index(["level", "horizon"])  # noqa: E731
    cells = [("complete", "none", "complete, no correction"), ("factory_like", "none", "factory_like, no correction"),
             ("factory_like", "exact", "factory_like, exact c"), ("factory_like", "audit 4 weeks", "factory_like, 4-week audit c"),
             ("typical", "none", "typical, no correction"), ("typical", "audit 4 weeks", "typical, 4-week audit c"),
             ("poor", "none", "poor, no correction"), ("poor", "audit 4 weeks", "poor, 4-week audit c")]
    main = [[name, *(pct(get(tuned, p, s).at[(v, h), "coverage"], 1) for v in (0.8, 0.9) for h in HORIZONS)] for p, s, name in cells]
    other = c[c.k == "likelihood"]
    if len(other):
        main += [[f"{name}, second k", *(pct(get(other, p, s).at[(v, h), "coverage"], 1) for v in (0.8, 0.9) for h in HORIZONS)]
                 for p, s, name in (cells[0], cells[2])]
    bins = []
    for p, s, name in (cells[0], cells[2]):
        for days in tuned[(tuned.preset == p) & (tuned.days != "all")].days.unique():
            g = get(tuned, p, s, days)
            bins.append([name, days, f"{int(g.at[(0.8, 7), 'rows']):,}", int(g.at[(0.8, 7), "machines"]),
                         *(pct(g.at[(v, h), "coverage"]) + ("" if g.at[(v, h), "ok"] in (True, None) else " (fail)") for v in (0.8, 0.9) for h in HORIZONS)])
    g, k = get(tuned, "complete", "none"), T["A_k"]
    return f"""## A. Risk ranges

**Question:** can we show a range for a machine's risk, such as 18% to 30%? The range describes the machine's risk. It does not say whether the machine will break down.

**Test:** the share of machine-weeks whose range contains the simulator's true risk must be within 5 points of 80% and 90% overall, and within 10 points in every group by days observed.

**Answer: no range passes.** The app must not show one.

{md(["Records", *(f"{v} range, {h} days" for v in ("80%", "90%") for h in HORIZONS)], main)}

- **The ranges are too narrow, even with complete records.** On `complete`, the 80% range for 7 days contains the true risk {pct(g.at[(0.8, 7), "coverage"], 1)} of the time (95% interval {pct(g.at[(0.8, 7), "low"], 1)} to {pct(g.at[(0.8, 7), "high"], 1)}). The true risk lies above the range in {pct(g.at[(0.8, 7), "above_range"], 1)} of machine-weeks and below it in {pct(g.at[(0.8, 7), "below_range"], 1)}, so a shift alone would not repair it.
- **The second k does not help.** It was chosen by likelihood instead of forecast score: {k.k_likelihood.min():.0f} to {k.k_likelihood.max():.0f} days, against 180 or 365 for the tuned k.
- **Likely reason, not tested here:** the method assumes that each machine has one constant breakdown rate. In the simulator, risk also changes with wear, age and maintenance. The ranges also leave out the uncertainty in the type rate and in the calibration.
- **Correction helps but is not enough.** Without it, ranges for `poor` contain the true risk about half the time or less (80% range).

Coverage by days observed. "Fail" means more than 10 points from the target:

{md(["Records", "Days observed", "Machine-weeks", "Machines", *(f"{v}, {h} d" for v in ("80%", "90%") for h in HORIZONS)], bins)}

In `complete`, every machine has at least a year of records, so short histories can only be judged on `factory_like`.

![Range width against days observed](figure2_range_width.png)

*Figure 2. SIMULATED. More history makes the ranges narrower, but they are already too narrow. This figure is for the thesis, not for the app.*

### What the app shows instead

The fallback declared before the results: days observed, recorded breakdowns, and **how much of this estimate is from this machine's own record**, which is days / (days + k). The rest comes from the average of its machine type. It must never be called confidence or reliability.

{md(["Days observed", "Machine-weeks", "Median days", "Median recorded breakdowns", "Median share from own record", "Lowest to highest"],
    [[x.bin, f"{x.rows:,}", f"{x.median_days:.0f}", f"{x.median_breakdowns:.0f}", pct(x.median_share), f"{pct(x.lowest_share)} to {pct(x.highest_share)}"] for x in own.itertuples()])}

The share depends on k, which was 180 in F1 and F2 and 365 in F3 and F4. That is why it does not rise in the last row, and why this number can jump when the model is refitted."""


def part_b(T: dict) -> str:
    b = T["B_evidence"]
    main = b[b.verdict.notna()]
    rows = lambda m: [[x.E, x.horizon, f"{x.slope_low_evidence:.2f} to {x.slope_high_evidence:.2f}", small_p(x.p_value), small_p(x.p_adjusted),  # noqa: E731
                       f"{x.effect:.3f}", f"{x.effect_p95:.3f}", x.verdict] for x in main[main.model == m].sort_values(["E", "horizon"]).itertuples()]
    head = ["Evidence", "Days ahead", "Slope, little to much evidence", "p", "Adjusted p", "Effect", "Effect, 95th percentile", "Verdict"]
    s, raw = main[main.model == "shrunk_rate"], main[main.model != "shrunk_rate"]
    side = b[(b.model == "shrunk_rate") & b.verdict.isna()]
    side = side[~((side.preset == "complete") & (side.labels == "true"))]  # the same labels as recorded
    low = side[side.p_value < 0.05]
    none = (s.verdict == "no material effect").all()
    return f"""## B. Does the amount of evidence change how far a forecast can be trusted?

**Question:** at the same forecast, are machines with little history less well calibrated? The test adds evidence E to the recalibration: `logit P(y) = a + b*logit(p) + c*E + d*E*logit(p)`. "Effect" is the average change in probability when E is added. The limit is 0.02 (2 points).

**Answer for the selected model: {"no material effect, in all six tests. This is a null result." if none else "see the verdict column."}** `factory_like`, recorded labels:

{md(head, rows("shrunk_rate"))}

A slope of 1 is perfect. "Little" and "much" evidence are the 10th and 90th percentiles.

**Diagnostic: the same test on the raw rate** (breakdowns / days observed, no shrinkage):

{md(head, rows("raw rate (diagnostic)"))}

- The raw rate shows a clear statistical effect in all six tests (largest adjusted p {small_p(raw.p_adjusted.max())}): with little evidence its forecasts are too extreme. {(raw.verdict == "evidence matters").sum()} of the 6 are also above the 2-point limit.
- **So the test can detect an evidence effect. The likely reason it finds none in the selected model is shrinkage**, which gives a machine with little history a forecast close to its type average. The difference between the two models was not tested directly.
- This does not show that evidence is unimportant. It suggests that the selected model already takes the amount of evidence into account.
- Secondary tests of the selected model (other presets, true labels, an intercept per fold): {len(low)} of {len(side)} have p < 0.05 before any adjustment{" (" + "; ".join(f"`{x.preset}`, {x.E}, {x.horizon} days, p = {x.p_value:.3f}" for x in low.itertuples()) + ")" if len(low) else ""}. The largest effect is {side.effect.max():.3f}.
- Recorded breakdowns are already part of the forecast, so that test is harder to read than the one with days observed. In `complete`, days observed only measures calendar time."""


def part_c(r: dict, T: dict) -> str:
    m, sweep, a, c = T["C_methods"], T["C_sweep"], T["C_audits"], T["c"]
    rows = [[f"`{x.preset}`", x.method, f"{x.c:.2f}", f"{x.brier:.4f}",
             "" if x.method == "no correction" else f"{signed(x.brier_change)} ({interval(x.change_low, x.change_high)})", f"{x.ece:.3f}",
             *(signed(getattr(x, f"bias_{h}"), 3) for h in HORIZONS), x.worse or ""] for x in m.itertuples()]
    edge = [[f"`{p}`", f"{g.at[g.brier.idxmin(), 'c']:.2f}", f"{g[g.change < 0].c.min():.2f} to {g[(g.change < 0) & (g.c < 1)].c.max():.2f}",
             signed(g.change.min())] for p, g in ((p, sweep[sweep.preset == p]) for p in PRESETS)]
    audit = [[f"`{x.preset}`", x.who, x.weeks, f"{x.median_breakdowns:.0f}", f"{x.c_p5:.2f} to {x.c_p95:.2f}", pct(x.lowers_brier, 1),
              pct(x.changes_nothing, 1), pct(x.raises_brier, 1)] for x in a.itertuples()]
    share = lambda who, w: a[(a.who == who) & (a.weeks == w)].lowers_brier  # noqa: E731
    worse = m[m.worse.fillna("") != ""]
    four = m[m.method == "audit 4 weeks"].set_index("preset")
    recorded = m[m.preset.isin(PRESETS) & (m.method == "audit 4 weeks")].brier_change_on_recorded_labels
    exact = c[c.source == "exact"].groupby("preset").c.mean()
    minus = m[m.method == "exact c - 0.10"].set_index("preset")
    unclear = [f"`{p}`" for p in PRESETS if minus.at[p, "change_low"] < 0 < minus.at[p, "change_high"]]
    return f"""## C. Correcting for breakdowns that were never written down

**Method:** `p_corrected = 1 - (1 - p)^(1/c)`, where c is the share of breakdowns that reach the record. A factory can estimate c with a short audit: someone independent counts every breakdown for a few weeks, and the count is compared with the book. The exact c here is about {exact["typical"]:.2f} (`typical`), {exact["poor"]:.2f} (`poor`) and {exact["factory_like"]:.2f} (`factory_like`).

**Answer: {"it works on all three presets" if four.loc[list(PRESETS), "passes"].astype(bool).all() else "it does not pass on every preset"} with c from a 4-week audit.** The Brier score improves, and the average error is within 2 points at every horizon. Common rows, true labels:

{md(["Records", "c from", "c", "Brier", "Change (95% interval)", "ECE", *(f"Bias, {h} d" for h in HORIZONS), "Worse on"], rows)}

Bias is the mean forecast minus the true rate. ECE is the average calibration error.

![Calibration curves by preset](figure1_calibration_by_preset.png)

*Figure 1. SIMULATED. Each point is one tenth of the machine-weeks, all folds together. Above the dashed line, the forecast is too low.*

### When it makes things worse

{chr(10).join(f"- **`{x.preset}`, {x.method}:** worse on {x.worse}. Mean absolute bias rises from {m[(m.preset == x.preset) & (m.method == 'no correction')].mean_abs_bias.iloc[0]:.3f} to {x.mean_abs_bias:.3f}; Brier change {signed(x.brier_change)} ({interval(x.change_low, x.change_high)})." for x in worse.itertuples()) or "- No tested case was worse by the declared rule."}
- **A c that is 0.10 too low** gives forecasts that are too high at every horizon and fails the 2-point bias limit on all three presets.{f" For {' and '.join(unclear)}, the Brier gain is no longer clear, because the interval includes 0." if unclear else ""}
- **A c that is 0.10 too high** leaves part of the problem in place. For `typical` and `factory_like` it reaches 1, so nothing is corrected.
- **Against the factory's own book, corrected forecasts look worse** (Brier {signed(recorded.min())} to {signed(recorded.max())}), because the book misses the same breakdowns. Only an audit can confirm the correction.
- The correction does not change the order of machines when one c is used for the whole floor. It cannot improve ranking.

One c for all folds, tried from 0.30 to 1.00:

{md(["Records", "Best c", "Range of c that lowers Brier", "Best Brier change"], edge)}

### How big an audit does a factory need?

**Descriptive only, not a pass/fail test.** 500 audits on random dates. "Lowers Brier" is the share of audits whose c improves the mean Brier score according to the sweep.

{md(["Records", "Who is audited", "Weeks", "Median breakdowns", "c, middle 90%", "Lowers Brier", "Changes nothing (c = 1)", "Raises Brier"], audit)}

- **Whole floor (up to 300 machines):** 2 weeks gave a useful c in at least {pct(share("whole floor", 2).min(), 1)} of audits.
- **50 machines:** at least {pct(share("50 machines", 2).min(), 1)} with 2 weeks, {pct(share("50 machines", 4).min(), 1)} with 4 weeks and {pct(share("50 machines", 8).min(), 1)} with 8 weeks. **For a small floor, plan for 4 to 8 weeks.**
- What counts is the number of breakdowns in the audit, about {a[(a.who == "50 machines") & (a.weeks == 4)].median_breakdowns.min():.0f} for 50 machines in 4 weeks. A factory with fewer breakdowns needs longer.
- An audit with no breakdowns, or with none of them in the book, gives no usable c. Nothing is corrected then (c = 1).

**This is a best case.** The simulator misses breakdowns at random within a line, which is exactly what the formula assumes. In a real factory, short or easy repairs are probably missed more often. People may also write down more while they are being audited, which makes c too high."""


def part_d(r: dict, T: dict) -> str:
    d, v = T["D_ranking"], r["D"]
    names = {"average_precision": ("Average precision", 4), "top10_hits": ("Top-10 hits", 2), "brier": ("Brier", 4), "bias": ("Bias", 4)}
    rows = [[f"`{p}`", names[m][0], f"{x.complete:.{names[m][1]}f}", f"{x.preset:.{names[m][1]}f}",
             f"{signed(x.difference, names[m][1])} ({interval(x.low, x.high, 3 if m == 'top10_hits' else names[m][1])})",
             ("Yes" if v[p]["within_limits"][m] else "**No**") if m in v[p]["within_limits"] else ""]
            for p in PRESETS for m in names for x in d[(d.preset_name == p) & (d.metric == m) & (d.horizon.astype(str) == "mean")].itertuples()]
    g = d[(d.horizon.astype(str) == "mean")].set_index(["preset_name", "metric"])
    lines = []
    for p in PRESETS:
        ap, top = g.loc[(p, "average_precision")], g.loc[(p, "top10_hits")]
        outside = [names[m][0] for m, ok in v[p]["within_limits"].items() if not ok]
        lines.append(f"- **`{p}`: {v[p]['wording']}.** Average precision {signed(ap.difference)} ({interval(ap.low, ap.high)}), "
                     f"Top-10 hits {signed(top.difference, 2)} ({interval(top.low, top.high, 3)}). "
                     + (f"Outside the limit: {' and '.join(outside)}." if outside else "Both intervals are inside the limits."))
    check = T["D_seed_check"]
    seeds = "; ".join(f"`{p}` {interval(*c[['low', 'high']].iloc[0], 3)}, {interval(*c[['low', 'high']].iloc[1], 3)}, {interval(*c[['low', 'high']].iloc[2], 3)}"
                      for p, c in check.groupby("preset", sort=False))
    unstable = [p for p, c in check.groupby("preset", sort=False) if c.inside.ne(v[p]["within_limits"]["top10_hits"]).any()]
    ap_high = g.xs("average_precision", level="metric").high
    return f"""## D. Do poor records hurt the ranking, or only the probabilities?

Each preset minus `complete`, on the same machine-weeks with true labels, mean over horizons and folds. No correction is applied. Limits: ±0.02 for average precision, ±0.5 for hits among the 10 highest-risk machines each week.

{chr(10).join(lines)}

{md(["Records", "Metric", "complete", "Preset", "Difference (95% interval)", "Interval inside the limit"], rows)}

- **Probabilities are damaged far more clearly than ranking.** Bias passes the 2-point limit in all three presets, and part C shows that much of it can be repaired.
- "Survives" means that any loss is inside the limits, not that there is none. The average precision interval lies below 0 for {" and ".join(f"`{p}`" for p in PRESETS if ap_high[p] < -0.001)}{"; for `typical` it only just does" if -0.001 <= ap_high["typical"] < 0 else ""}.
- The limits were fixed beforehand and are applied as written, even where a result only just misses one.
- {"**The Top-10 result for " + " and ".join(f"`{p}`" for p in unstable) + " is a borderline case.** With other random draws it lands on either side of the limit. The declared result, with bootstrap seed 42, stands." if unstable else "The Top-10 results do not change with other random draws."} Added after the results as a check, not a new rule, with bootstrap seeds 1, 2 and 3: {seeds}.
- Top-10 intervals are approximate. A machine drawn twice takes two of the ten places, so the interval is not centred on the measured difference."""


def build(r: dict, plan: dict, manifest: dict) -> str:
    T = {k: pd.DataFrame(v) for k, v in r["tables"].items()}
    A, m, b = r["A"]["verdict"], T["C_methods"].set_index(["preset", "method"]), T["B_evidence"]
    main = b[b.verdict.notna() & (b.model == "shrunk_rate")]
    if r["A"]["method_passes"] or r["A"]["app_may_show_range"]:
        raise PlanError("part A now passes; its text was written for the fallback and must be rewritten")
    table = [["A", f"Ranges with the {k} k ({'tuned for the forecast score' if k == 'tuned for Brier' else 'chosen by likelihood'})".replace("the tuned for Brier k", "the first k").replace("the likelihood k", "the second k"), name, YES[ok]]
             for k, x in A.items() for name, ok in x.items()]
    table += [["B", "Evidence changes how far the forecast can be trusted", "factory_like, 6 tests",
               "; ".join(f"{n} × {v}" for v, n in main.verdict.value_counts().items())]]
    table += [["C", "Correction with c from a 4-week audit", p, YES[bool(m.at[(p, "audit 4 weeks"), "passes"])]] for p in PRESETS]
    table += [["D", "Ranking kept", p, YES[r["D"][p]["ranking_kept"]]] for p in PRESETS]
    table += [["D", "Probabilities damaged", p, "Yes" if r["D"][p]["probabilities_damaged"] else "No"] for p in PRESETS]
    text = f"""# Phase 7a: prediction reliability (N2)

> **SIMULATED DATA** (seed 42, folds F1 to F4). These are not results from a real factory. The final test has not been run and its seeds have not been generated.

Rules and limits: `protocol/reliability_v1.yaml` (sha256 `{plan["sha256"][:16]}`), committed before any result here was computed. Protocol sha256 `{manifest["protocol"][:16]}`. Written by `reliability/report.py`. Model: the shrunk past rate selected in Phase 6a, on `breakdown_only`. Lower Brier is better.

## Results against the declared limits

{md(["Part", "What was tested", "Records", "Result"], table)}

## Plain answers

- **A. Can we show a risk range? No.** Both versions are too narrow, even with complete records. The app shows the evidence behind the forecast instead.
- **B. Does the amount of evidence change how far a forecast can be trusted? Not materially for the selected model.** It does for a raw rate, at 14 and 30 days with recorded breakdowns as evidence. Shrinkage is the likely reason for the difference.
- **C. Can unlogged breakdowns be corrected for? Yes, in the simulator, if c comes from an audit.** Correcting when nothing is missing, or with a c that is too low, makes forecasts too high.
- **D. Do poor records hurt the ranking or the probabilities? Mostly the probabilities.** The ranking loss is small. It stays inside the limits only for {" and ".join(f"`{p}`" for p in PRESETS if r["D"][p]["ranking_kept"]) or "no preset"}. `factory_like` misses by {max(0, -0.5 - T["D_ranking"].query("preset_name == 'factory_like' and metric == 'top10_hits' and horizon == 'mean'").low.iloc[0]):.3f} of a hit, a borderline case.

{part_a(r, T)}

{part_b(T)}

{part_c(r, T)}

{part_d(r, T)}

## Limits

- **One simulated factory.** The same frozen analysis should be repeated on the reserved seeds in the final evaluation.
- **Known beforehand:** Brier, average precision, bias and gap closed per preset were already in `MODEL_COMPARISON.md` when the limits were set. So the limits in part D, and the size of the bias that part C corrects, were not chosen blind. Coverage, the evidence tests, the correction, the audits, the Top-10 intervals and the average precision intervals are new.
- These folds were also used to choose the model.
- Weekly windows overlap. All intervals and tests therefore resample or group whole machines ({plan["bootstrap"]["draws"]:,} draws; {plan["B_evidence"]["effect_draws"]} for the effects in part B).
- Parts C and D use the {r["common_rows"]:,} machine-weeks shared by all presets. Parts A and B use every evaluation row of a preset.
- A true risk counts as inside a range if it is within 0.001 of it. In a fully closed week the true 7-day risk is exactly 0, which no range can reach.
- Part B leaves out machine-weeks with 0 days observed or no planned working day in the window. Both have no usable log-odds or evidence.
- Files: `numbers.csv` (every number), `results.json`, `manifest.json` (hashes and package versions), and both figures as PNG and PDF.
"""
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m reliability.report", description="RELIABILITY.md and its figures (SIMULATED).")
    ap.add_argument("--out", required=True, type=Path, help="folder with results.json and manifest.json")
    args = ap.parse_args(argv)
    try:
        manifest, plan = json.loads((args.out / "manifest.json").read_text(encoding="utf-8")), load_plan()
        if manifest["results"] != sha256(args.out / "results.json") or manifest["plan"] != plan["sha256"]:
            raise PlanError("results.json does not match its manifest or the committed plan; run the analysis again")
        r = json.loads((args.out / "results.json").read_text(encoding="utf-8"))
        text = build(r, plan, manifest)
    except (PlanError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    calibration_curves(pd.DataFrame(r["tables"]["C_curves"]), args.out)
    range_width(pd.DataFrame(r["tables"]["A_width"]), args.out, "Failed its test: not for the app")
    (args.out / "RELIABILITY.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {args.out / 'RELIABILITY.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
