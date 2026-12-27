"""Score the saved predictions, apply the declared selection, and write MODEL_COMPARISON.md.

    python -m comparison.report --select ...   primary cell only: saves selection.json (recorded labels)
    python -m comparison.report ...            the full report, after every stage has run

SIMULATED DATA. True labels are read here for the evaluation the protocol declares, never for selection.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dataset.features import FEATURE_SETS
from dataset.fold_report import load_preset
from dataset.protocol import HORIZONS, Protocol, common_rows, load_protocol
from dataset.tables import read_table

from .candidates import LEARNED, MODELS, SIMPLE, load_candidates
from .metrics import ordering_violations, paired_bootstrap, scores
from .run import RunError, job_path, sha256
from .select import rank_models, tied_models

NAMES = {"prevalence": "Prevalence (floor)", "shrunk_rate": "Shrunk past rate", "logistic_regression": "Logistic regression",
         "random_forest": "Random Forest", "hist_gradient_boosting": "HistGradientBoosting", "xgboost": "XGBoost"}
KEYS = ["machine_id", "landmark"]


# --------------------------------------------------------------------------- reading


def load_predictions(out: Path, labels: pd.DataFrame, protocol: Protocol, preset: str, feature_set: str, model: str,
                     trained_on: str = "recorded", staged: bool = True) -> dict[str, pd.DataFrame]:
    """Per fold: the saved predictions joined to the labels of exactly the declared evaluation rows."""
    result = {}
    for fold in protocol.folds:
        path = job_path(out, {"labels": trained_on, "preset": preset, "feature_set": feature_set, "fold": fold.name,
                              "model": model, "staged": staged})
        record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        table = path.with_suffix(".csv.gz")
        if record["protocol"] != protocol.sha256 or record["candidates"] != load_candidates()["sha256"] \
                or record["predictions"] != sha256(table):
            raise RunError(f"{table} does not match its settings, the protocol or the candidate list; run it again")
        rows = labels[protocol.block_rows(labels, fold, "evaluation", feature_set, HORIZONS[-1])]
        merged = rows.merge(read_table(table), on=KEYS, how="left", validate="one_to_one")
        if merged["p7"].isna().any() or len(merged) != record["rows"]:
            raise RunError(f"{table} does not cover the declared evaluation rows")
        merged.attrs["record"] = record
        result[fold.name] = merged
    return result


def score_table(blocks: dict[str, pd.DataFrame], y: str = "y{}", p: str = "p{}", closures: str = "all") -> pd.DataFrame:
    """One row per fold and horizon. ``closures``: all rows, or 'none' to leave out windows with a closure."""
    out = []
    for fold, d in blocks.items():
        for h in HORIZONS:
            e = d if closures == "all" else d[~d[f"closure_{h}"].astype(bool)]
            out.append({"fold": fold, "horizon": h, **scores(e[y.format(h)], e[p.format(h)], e["landmark"], e["machine_id"])})
    return pd.DataFrame(out)


def means(table: pd.DataFrame) -> dict[str, float]:
    return {k: float(table[k].mean()) for k in ("brier", "average_precision")}


def select_primary(out: Path, labels: pd.DataFrame, protocol: Protocol) -> dict:
    cell, width = protocol.raw["selection"]["cell"], protocol.raw["selection"]["tie"]["max_brier_difference"]
    recorded = labels.drop(columns=[c for c in labels if c.endswith("_true")])  # selection cannot see the truth
    s = {m: means(score_table(load_predictions(out, recorded, protocol, cell["preset"], cell["feature_set"], m))) for m in MODELS}
    order = rank_models(s, width)
    return {"simulated": True, "cell": cell, "labels": "recorded", "scores": s, "tie_width": width, "tied": tied_models(s, width),
            "order": list(order), "winner": order[0], "runner_up": order[1], "protocol": protocol.sha256,
            "candidates": load_candidates()["sha256"]}


# --------------------------------------------------------------------------- report


def _table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(map(str, r)) + " |" for r in rows)]


def _ci(c: dict) -> str:
    return f"{c['difference']:+.4f} ({c['low']:+.4f} to {c['high']:+.4f})"


def _clear(c: dict) -> bool:
    return c["low"] > 0 or c["high"] < 0


def _pair(blocks: dict[str, dict[str, pd.DataFrame]], a: str, b: str, y: str, metric: str) -> dict:
    boot = load_candidates()["bootstrap"]
    joined = [blocks[a][f].merge(blocks[b][f][[*KEYS, *(f"p{h}" for h in HORIZONS)]], on=KEYS, suffixes=("", "_b"),
                                 validate="one_to_one") for f in blocks[a]]
    return paired_bootstrap(joined, "p{}", "p{}_b", y, draws=boot["draws"], seed=boot["seed"], metric=metric)


def _on(blocks: dict[str, pd.DataFrame], keys: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {f: d.merge(keys, on=KEYS, validate="one_to_one") for f, d in blocks.items()}


def _gap_reference(gap: dict, view: str = "common") -> dict[str, float]:
    f = pd.DataFrame(gap[view]["folds"])
    out = {"floor": f["floor"].mean(), "best": f["best"].mean()}
    for h, g in f.groupby("horizon"):
        out[f"floor{h}"], out[f"best{h}"] = g["floor"].mean(), g["best"].mean()
    return out


def _closed(brier: float, ref: dict, h: str = "") -> str:
    return f"{(ref[f'floor{h}'] - brier) / (ref[f'floor{h}'] - ref[f'best{h}']):.0%}"


def build_report(out: Path, datasets: Path, prefix: str, protocol: Protocol, gap: dict) -> tuple[str, pd.DataFrame, dict]:
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    if selection["protocol"] != protocol.sha256 or selection["candidates"] != load_candidates()["sha256"]:
        raise RunError("selection.json belongs to another protocol or candidate list")
    winner, runner, width = selection["winner"], selection["runner_up"], selection["tie_width"]
    preset0, set0 = selection["cell"]["preset"], selection["cell"]["feature_set"]
    labels = {p: load_preset(datasets, prefix, p, protocol)[0] for p in protocol.presets}
    keys = common_rows(labels)
    ref = _gap_reference(gap)

    # ---- every cell and model
    long, cells, hashes, seconds = [], {}, {}, 0.0
    for p in protocol.presets:
        for s in FEATURE_SETS:
            blocks = {m: load_predictions(out, labels[p], protocol, p, s, m) for m in MODELS}
            for m, b in blocks.items():
                for name, y, sub, rows in (("recorded", "y{}", b, "own"), ("true", "y{}_true", b, "own"),
                                           ("true", "y{}_true", _on(b, keys), "common")):
                    for c in ("all", "none"):
                        t = score_table(sub, y, closures=c)
                        long.append(t.assign(preset=p, feature_set=s, model=m, trained_on="recorded", scored_on=name, rows_used=rows,
                                             closure_windows="included" if c == "all" else "left out"))
                for f, d in b.items():
                    r = d.attrs["record"]
                    hashes[f"recorded/{p}/{s}/{f}/{m}"] = {"settings": r["settings"], "predictions": r["predictions"], "data": r["data"]}
                    seconds += r["seconds"]
            cells[p, s] = blocks if (p, s) == (preset0, set0) else {winner: blocks[winner]}
    for p in protocol.presets:
        for s in FEATURE_SETS:
            b = load_predictions(out, labels[p], protocol, p, s, winner, trained_on="true")
            for rows, sub in (("own", b), ("common", _on(b, keys))):
                for c in ("all", "none"):
                    long.append(score_table(sub, "y{}_true", closures=c).assign(
                        preset=p, feature_set=s, model=winner, trained_on="true (IMPOSSIBLE IN A REAL FACTORY)", scored_on="true",
                        rows_used=rows, closure_windows="included" if c == "all" else "left out"))
            for f, d in b.items():
                r = d.attrs["record"]
                hashes[f"true/{p}/{s}/{f}/{winner}"] = {"settings": r["settings"], "predictions": r["predictions"], "data": r["data"]}
    long = pd.concat(long, ignore_index=True)

    def pick(**where) -> pd.DataFrame:
        where = {"trained_on": "recorded", "closure_windows": "included", "rows_used": "own", **where}
        return long[np.logical_and.reduce([long[k] == v for k, v in where.items()])]

    primary = cells[preset0, set0]
    rec = {m: pick(preset=preset0, feature_set=set0, model=m, scored_on="recorded") for m in MODELS}
    tru = {m: pick(preset=preset0, feature_set=set0, model=m, scored_on="true", rows_used="common") for m in MODELS}

    # ---- paired comparisons
    learned = [m for m in selection["order"] if m in LEARNED]
    simple_vs = (learned[0], "shrunk_rate", "best learned model vs shrunk rate") if winner in SIMPLE else \
                (winner, "shrunk_rate", "winner vs shrunk rate")
    pairs = [(winner, runner, "winner vs runner-up")]
    if set(simple_vs[:2]) == {winner, runner}:
        pairs = [(winner, runner, f"winner vs runner-up (also {simple_vs[2]})")]
        simple_vs = pairs[0]
    else:
        pairs.append(simple_vs)
    if winner != "prevalence":
        pairs.append((winner, "prevalence", "winner vs prevalence"))
    boots = {(a, b, y, k): _pair(primary, a, b, y, k) for a, b, _ in pairs for y in ("y{}", "y{}_true")
             for k in ("brier", "average_precision")}

    # ---- verdict, in plain words
    tied = selection["tied"]
    simple_tied = [m for m in SIMPLE if m in tied]
    key = (*simple_vs[:2], "y{}", "brier")
    learned_ci = boots[key]
    verdict = [f"- **Selected: {NAMES[winner]}**, by the declared rule. Runner-up: {NAMES[runner]}."]
    if len(tied) > 1:
        verdict.append(f"- **It is a tie on Brier.** {len(tied)} models are within {width} of the lowest: "
                       f"{', '.join(NAMES[m] for m in tied)}. Average precision decided"
                       + (", and the winner also has the lowest Brier." if min(selection["scores"], key=lambda m: selection["scores"][m]["brier"]) == winner
                          else "; the winner does not have the lowest Brier."))
    else:
        verdict.append(f"- No other model is within {width} of its mean Brier.")
    if winner in SIMPLE:
        verdict.append(f"- **A simple model wins.** The best learned model, {NAMES[learned[0]]}, does not improve on it by the declared rule.")
    elif simple_tied:
        verdict.append(f"- **A simple model ties:** {', '.join(NAMES[m] for m in simple_tied)}.")
    a, b, _ = simple_vs
    word = (f"{NAMES[a]} is better" if learned_ci["high"] < 0 else f"{NAMES[b]} is better") if _clear(learned_ci) else \
        "the interval includes 0, so no clear difference is shown"
    verdict.append(f"- {NAMES[a]} minus {NAMES[b]}, mean Brier: {_ci(learned_ci)}; {word}.")
    other = runner if winner == "shrunk_rate" else "shrunk_rate"
    verdict.append(f"- On true labels, {NAMES[winner]} closes {_closed(tru[winner].brier.mean(), ref)} of the floor-to-best gap and {NAMES[other]} "
                   f"{_closed(tru[other].brier.mean(), ref)}. 100% cannot be reached (see the gap section).")

    md = ["# Phase 6a: model comparison on the development folds", "",
          "> **SIMULATED DATA** (seed 42, folds F1 to F4). These are not results from a real factory. The final test has not been run "
          "and its seeds have not been generated.", "",
          f"Protocol `{protocol.name}` sha256 `{protocol.sha256[:16]}`; candidates sha256 `{load_candidates()['sha256'][:16]}`. "
          "Written by `comparison/report.py`. Brier and ECE: lower is better. AP, ROC-AUC and Top-10: higher is better.", "",
          "## Verdict", "", *verdict, "",
          "## How much there was to gain", "",
          "From `GAP_CHECK.md`, before any fitting. Common rows, true labels, mean of four folds. The best score uses the simulator's true "
          "probability. It knows hidden machine quality, wear and the maintenance that will really happen, so no model can reach it.", ""]
    g = pd.DataFrame(gap["common"]["folds"]).groupby("horizon")
    md += _table(("Horizon", "Best Brier", "Floor Brier", "Gap", "Expected gap"),
                 [(f"{h} days", f"{x.best.mean():.4f}", f"{x.floor.mean():.4f}", f"{x.gap.mean():.4f}", f"{x.expected_gap.mean():.4f}") for h, x in g])
    c = gap["common"]["summary"]["realised_gap"]
    md += ["", f"Mean gap {c['difference']:.4f} (95% interval {c['low']:.4f} to {c['high']:.4f}).", "",
           f"## Primary cell: {preset0} + {set0}", "", "### Selection (recorded labels, calibrated probabilities)", "",
           "Mean with equal weight per horizon and fold.", ""]
    md += _table(("Place", "Model", "Mean Brier", "Above lowest", "Within tie", "Mean AP", "Brier on true labels", "Gap closed 7 / 14 / 30", "Gap closed, mean"),
                 [(i, NAMES[m], f"{selection['scores'][m]['brier']:.4f}",
                   f"{selection['scores'][m]['brier'] - min(x['brier'] for x in selection['scores'].values()):.4f}", "yes" if m in tied else "no",
                   f"{selection['scores'][m]['average_precision']:.4f}", f"{tru[m].brier.mean():.4f}",
                   " / ".join(_closed(tru[m][tru[m].horizon == h].brier.mean(), ref, str(h)) for h in HORIZONS), _closed(tru[m].brier.mean(), ref))
                  for i, m in enumerate(selection["order"], 1)])
    md += ["", "The gap uses true labels, but the models are trained on recorded ones, which miss some breakdowns. Part of the unclosed gap, and a "
           "negative value, can come from that. It never affects selection.", "",
           "### Paired differences", "",
           "First minus second, mean over horizons and folds, with 95% intervals from 2,000 draws of whole machines. A negative Brier "
           "difference favours the first. The winner was picked on these same rows and models are not refitted, so the intervals are too "
           "narrow and favour the winner.", ""]
    md += _table(("Comparison", "Models", "Brier, recorded", "AP, recorded", "Brier, true", "AP, true"),
                 [(what, f"{NAMES[a]} − {NAMES[b]}", *(_ci(boots[a, b, y, k]) for y in ("y{}", "y{}_true") for k in ("brier", "average_precision")))
                  for a, b, what in pairs])
    md += ["", "### Scores per horizon and fold (recorded labels)", "",
           "Top-10 hits are positives among the ten highest risks per week, out of 10. Capture is the share of all positive machines found; "
           "\"max\" is the most that ten picks could find.", ""]
    for h in HORIZONS:
        rows = []
        for m in selection["order"]:
            t = rec[m][rec[m].horizon == h]
            for r in t.itertuples():
                rows.append((NAMES[m], r.fold, f"{r.rows:,}", r.machines, f"{r.positives:,}", f"{r.prevalence:.3f}", f"{r.brier:.4f}",
                             f"{r.average_precision:.3f}", f"{r.roc_auc:.3f}", f"{r.ece:.3f}", f"{r.top10_hits:.2f}",
                             f"{r.top10_capture:.1%} (max {r.top10_max_capture:.1%})"))
            rows.append((f"**{NAMES[m]}**", "**Mean**", "", "", "", f"{t.prevalence.mean():.3f}", f"**{t.brier.mean():.4f}**",
                         f"{t.average_precision.mean():.3f}", f"{t.roc_auc.mean():.3f}", f"{t.ece.mean():.3f}", f"{t.top10_hits.mean():.2f}",
                         f"{t.top10_capture.mean():.1%} (max {t.top10_max_capture.mean():.1%})"))
        md += [f"**{h} days**", "", *_table(("Model", "Fold", "Rows", "Machines", "Positives", "Prevalence", "Brier", "AP", "ROC-AUC", "ECE",
                                            "Top-10 hits", "Top-10 capture"), rows), ""]
    md += ["### With and without closure windows (recorded labels)", "",
           "Only the folds where closures occur: F4 for 7 and 14 days, F2 and F4 for 30 days.", ""]
    rows = []
    for m in selection["order"]:
        no = pick(preset=preset0, feature_set=set0, model=m, scored_on="recorded", closure_windows="left out")
        both = rec[m].merge(no, on=["fold", "horizon"], suffixes=("", "_no"))
        for r in both[both.rows != both.rows_no].sort_values(["horizon", "fold"]).itertuples():
            rows.append((NAMES[m], r.horizon, r.fold, f"{r.rows:,}", f"{r.rows_no:,}", f"{r.prevalence:.3f}", f"{r.prevalence_no:.3f}",
                         f"{r.brier:.4f}", f"{r.brier_no:.4f}", f"{r.average_precision:.3f}", f"{r.average_precision_no:.3f}",
                         f"{r.ece:.3f}", f"{r.ece_no:.3f}"))
    md += _table(("Model", "Horizon", "Fold", "Rows", "Rows, no closure", "Prevalence", "no closure", "Brier", "no closure", "AP", "no closure",
                  "ECE", "no closure"), rows)

    # ---- ordering
    md += ["", "### Ordering of p7, p14 and p30", "",
           "All six candidates use the three-stage form, so violations are impossible by design. As a check, the learned models were refitted "
           "separately for each horizon with the settings tuned for the staged form (not retuned).", ""]
    rows = []
    for m in LEARNED:
        sep = load_predictions(out, labels[preset0], protocol, preset0, set0, m, staged=False)
        n = sum(len(d) for d in sep.values())
        count = lambda blocks: sum(ordering_violations(d[[f"p{h}" for h in HORIZONS]].to_numpy()) for d in blocks.values())  # noqa: E731
        t = score_table(sep)
        rows.append((NAMES[m], f"{n:,}", count(primary[m]), f"{count(sep):,} ({count(sep) / n:.2%})", f"{rec[m].brier.mean():.4f}", f"{t.brier.mean():.4f}"))
        for f, d in sep.items():
            hashes[f"recorded/{preset0}/{set0}/{f}/{m}_separate"] = {"settings": d.attrs["record"]["settings"],
                                                                     "predictions": d.attrs["record"]["predictions"], "data": d.attrs["record"]["data"]}
    md += _table(("Model", "Rows", "Violations, staged", "Violations, separate", "Mean Brier, staged", "Mean Brier, separate"), rows)

    # ---- settings
    md += ["", "### Settings chosen inside each training block", ""]
    folds = [f.name for f in protocol.folds]
    md += _table(("Model", *folds), [(NAMES[m], *(", ".join(f"{k}={v}" for k, v in primary[m][f].attrs["record"]["settings"].items()) or "–" for f in folds))
                                     for m in MODELS if m != "prevalence"])
    slopes = [(NAMES[m], *(" / ".join(f"{c['slope']:.2f}" for c in primary[m][f].attrs["record"]["calibration"].values()) for f in folds))
              for m in MODELS if m != "prevalence"]
    md += ["", "Calibration slopes per stage (1 = no change needed, below 1 = the raw model was too spread out, below 0 = the ranking was reversed):", "",
           *_table(("Model", *folds), slopes)]

    # ---- all cells
    md += ["", "## All cells", "",
           f"Mean Brier over horizons and folds, each cell's own rows, recorded labels. The selected type, {NAMES[winner]}, is the main result "
           "in every cell. The last columns apply the same rule within each cell (secondary). Do not compare rows of different presets here: "
           "their labels and machines differ.", ""]
    rows, winners = [], {}
    for p in protocol.presets:
        for s in FEATURE_SETS:
            sc = {m: means(pick(preset=p, feature_set=s, model=m, scored_on="recorded")) for m in MODELS}
            order, t = rank_models(sc, width), tied_models(sc, width)
            winners[p, s] = order[0]
            rows.append((p, s, *(f"**{sc[m]['brier']:.4f}**" if m == winner else f"{sc[m]['brier']:.4f}" for m in MODELS), NAMES[order[0]],
                         ", ".join(NAMES[m] for m in t if m != order[0]) or "–"))
    md += _table(("Preset", "Feature set", *(NAMES[m] for m in MODELS), "Winner of the cell", "Tied with it"), rows)
    md += ["", "`breakdown_only_nocal` cannot see closures and is also fitted without closure windows. Any difference from `breakdown_only` mixes "
           "both changes, so it does not measure what the calendar is worth. Under `factory_like`, `full` adds only fault features. The shrunk rate "
           "uses only breakdown counts, days observed, type and planned working days, so `full` and `breakdown_only` give it the same result.", "",
           "Mean average precision, same rows:", ""]
    md += _table(("Preset", "Feature set", *(NAMES[m] for m in MODELS)),
                 [(p, s, *(f"{pick(preset=p, feature_set=s, model=m, scored_on='recorded').average_precision.mean():.4f}" for m in MODELS))
                  for p in protocol.presets for s in FEATURE_SETS])

    # ---- presets
    n = len(cells[preset0, set0][winner]["F1"])
    common_n = [len(d) for d in _on(primary[winner], keys).values()]
    md += ["", "## Effect of record quality (true labels, common rows)", "",
           f"{NAMES[winner]} in every cell, scored on the same {sum(common_n):,} machine-weeks. This is the declared comparison between presets.", "",
           "- **Trained on recorded labels:** the total effect of poor records.",
           "- **Trained on true labels:** the same recorded features, but true labels for training and calibration. "
           "**IMPOSSIBLE IN A REAL FACTORY.** It separates damage to the features from damage to the labels, and is never used for selection.",
           "- **A negative gap closed** means worse than a constant that knows the true breakdown rate. The column \"mean forecast minus true "
           "rate\" shows how much of this comes from breakdowns that were never logged.", ""]
    rows = []
    for s in FEATURE_SETS:
        for p in protocol.presets:
            r = pick(preset=p, feature_set=s, model=winner, scored_on="true", rows_used="common")
            d = pick(preset=p, feature_set=s, model=winner, scored_on="true", rows_used="common", trained_on="true (IMPOSSIBLE IN A REAL FACTORY)")
            rows.append((s, p, *(f"{r[r.horizon == h].brier.mean():.4f}" for h in HORIZONS), f"{r.brier.mean():.4f}", _closed(r.brier.mean(), ref),
                         f"{r.average_precision.mean():.4f}", f"{(r.mean_p - r.prevalence).mean():+.3f}", f"{d.brier.mean():.4f}", _closed(d.brier.mean(), ref)))
    md += _table(("Feature set", "Preset", "Brier 7", "Brier 14", "Brier 30", "Mean Brier", "Gap closed", "Mean AP", "Mean forecast minus true rate",
                  "Mean Brier, true-label training", "Gap closed, true-label training"), rows)
    boot = load_candidates()["bootstrap"]
    rows = []
    for s in FEATURE_SETS:
        base = _on(cells["complete", s][winner], keys)
        for p in protocol.presets:
            if p != "complete":
                other = _on(cells[p, s][winner], keys)
                joined = [other[f].merge(base[f][[*KEYS, *(f"p{h}" for h in HORIZONS)]], on=KEYS, suffixes=("", "_b"), validate="one_to_one") for f in other]
                rows.append((s, f"{p} − complete", _ci(paired_bootstrap(joined, "p{}", "p{}_b", "y{}_true", draws=boot["draws"], seed=boot["seed"]))))
    md += ["", "Paired difference from `complete` records, mean Brier on true labels (positive = worse than complete records):", "",
           *_table(("Feature set", "Comparison", "Difference (95% interval)"), rows)]
    md += ["", "## Limits", "",
           "- One simulated factory (seed 42). The reserved seeds will show how far this carries over.",
           "- Weekly windows overlap, so the number of machines, not rows, is the real sample size.",
           "- The simulator's settings are mostly assumptions, still to be reviewed by the maintenance expert.",
           "- The simulator gives every machine a lasting hidden quality and a rate that depends on its type. That is close to what the shrunk "
           "rate assumes, so this data may favour it. Real machines may behave differently.",
           "- Many comparisons are shown. Only the primary cell was used to choose a model type.",
           f"- Files: `metrics.csv` has every score; `manifest.json` has settings, hashes and package versions. Fitting took "
           f"{seconds / 60:.0f} minutes of computing time for the recorded-label models."]
    selection_boot = {f"{a} - {b} | {'recorded' if y == 'y{}' else 'true'} | {k}": v for (a, b, y, k), v in boots.items()}
    manifest = {"simulated": True, "protocol": protocol.sha256, "candidates": load_candidates()["sha256"], "selection": selection,
                "paired_differences": selection_boot, "cell_winners": {f"{p}/{s}": m for (p, s), m in winners.items()},
                "environment": {x: json.loads((out / f"environment_{x}.json").read_text(encoding="utf-8")) for x in ("primary", "cells", "diagnostic")},
                "jobs": hashes}
    assert n == common_n[0]  # the primary cell's rows are the common rows
    return "\n".join(md) + "\n", long, manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m comparison.report", description="Selection and MODEL_COMPARISON.md.")
    ap.add_argument("--datasets", required=True, type=Path)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", type=Path, help="folder for MODEL_COMPARISON.md, metrics.csv and manifest.json")
    ap.add_argument("--select", action="store_true", help="apply the selection rule to the primary cell and save it")
    args = ap.parse_args(argv)
    protocol = load_protocol()
    try:
        if args.select:
            preset = protocol.raw["selection"]["cell"]["preset"]
            chosen = select_primary(args.results, load_preset(args.datasets, args.prefix, preset, protocol)[0], protocol)
            text = json.dumps(chosen, indent=2) + "\n"
            path = args.results / "selection.json"
            if path.is_file() and path.read_text(encoding="utf-8") != text:
                raise RunError("a different selection is already saved; it may not be replaced silently")
            path.write_text(text, encoding="utf-8", newline="\n")
            print(text)
            return 0
        if not args.out:
            ap.error("--out is needed for the report")
        gap = json.loads((Path(__file__).parent / "gap_check.json").read_text(encoding="utf-8"))
        text, long, manifest = build_report(args.results, args.datasets, args.prefix, protocol, gap)
    except (RunError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    first = ["preset", "feature_set", "model", "trained_on", "scored_on", "rows_used", "closure_windows", "fold", "horizon"]
    long.insert(0, "data", "SIMULATED")
    long[["data", *first, *(c for c in long if c not in first and c != "data")]].to_csv(
        args.out / "metrics.csv", index=False, float_format="%.6g", lineterminator="\n")
    (args.out / "MODEL_COMPARISON.md").write_text(text, encoding="utf-8", newline="\n")
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.out / 'MODEL_COMPARISON.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
