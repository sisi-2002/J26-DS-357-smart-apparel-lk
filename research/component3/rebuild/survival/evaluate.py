"""Score the saved curves, apply the committed rules and describe the gaps. SIMULATED DATA.

    python -m survival.evaluate --runs simulator/runs --datasets datasets --prefix simulated_v1_calibrated \
        --results survival/results --out survival --workers 3

Writes results.json, numbers.csv and manifest.json. True labels are used only where the rules call for them.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, Sequence

from comparison.run import KEYS, RunError, environment, load_table, sha256

import numpy as np
import pandas as pd

from comparison.metrics import machine_draws
from dataset.protocol import HORIZONS, load_protocol
from dataset.records import RecordsError
from dataset.tables import read_table
from dataset.truth_labels import TruthError, true_breakdowns
from reliability.correction import audit_window, logged_share

from .curves import DAYS, corrected, kaplan_meier, median_day
from .metrics import c_index_draws, happened, ibs, ibs_difference, interval, risk_score
from .models import SurvivalModel, fitting_rows, stages_of
from .outcome import check_against_labels, cut, fold_outcome, gaps, recorded
from .plan import DIAGNOSTIC, MODELS, REFERENCE, SurvivalError, load_rules, require_committed
from .run import cells, code_hash, job_path, primary

STRONGER = (10_000, 100_000)  # Cox penalties of the added check, beyond the committed grid; never used for selection
S, RAW = [f"s{d}" for d in DAYS], [f"raw{d}" for d in DAYS]


class Cell:
    """One preset and feature set: per fold the rows (keys, time, event) and every model's curves."""

    def __init__(self, preset: str, feature_set: str, blocks: list[pd.DataFrame], curves: dict[str, list[np.ndarray]], raw: dict, records: dict):
        self.preset, self.feature_set, self.blocks, self.curves, self.raw, self.records = preset, feature_set, blocks, curves, raw, records


def load_cell(preset: str, feature_set: str, runs: Path, datasets: Path, prefix: str, results: Path) -> tuple[Cell, dict]:
    protocol, rules = load_protocol(), load_rules()
    name = f"{prefix}_{preset}_s{protocol.development_seed}"
    table, hashes = load_table(Path(datasets) / name, False)
    records, breakdowns = recorded(Path(runs) / name, Path(datasets) / name)
    ends = records.machines.set_index(records.machines["machine_id"].astype(str))["records_end"]
    models = [*MODELS, DIAGNOSTIC] if (preset, feature_set) == primary() else list(MODELS)
    blocks, curves, raw, notes = [], {m: [] for m in models}, {m: [] for m in models}, {}
    for fold in protocol.folds:
        full = fold_outcome(table, fold, breakdowns, ends)
        check_against_labels(table, full)
        keep = protocol.block_rows(table, fold, "evaluation", feature_set, HORIZONS[-1])
        o = cut(full[keep].astype({"time": int, "event": bool}))
        block = pd.concat([table.loc[keep, [*KEYS, "closure_30"]], o], axis=1).reset_index(drop=True)
        for m in models:
            path = job_path(results, {"preset": preset, "feature_set": feature_set, "fold": fold.name, "model": m})
            record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            if record["rules"] != rules["sha256"] or record["protocol"] != protocol.sha256 or record["code"] != code_hash() \
                    or record["data"] != hashes or record["curves"] != sha256(path.with_suffix(".csv.gz")):
                raise SurvivalError(f"{path} does not match the rules, the code or the data; run it again")
            d = read_table(path.with_suffix(".csv.gz"))
            if not d[KEYS].equals(block[KEYS]):
                raise SurvivalError(f"{path} does not cover the declared evaluation rows")
            curves[m].append(d[S].to_numpy())
            if RAW[0] in d:
                raw[m].append(d[RAW].to_numpy())
            notes[m, fold.name] = record
        blocks.append(block)
    return Cell(preset, feature_set, blocks, curves, raw, notes), hashes


def score(blocks: Sequence[pd.DataFrame], curves: dict[str, list[np.ndarray]], boot: dict, label: dict) -> pd.DataFrame:
    """IBS and both C-indices per model, and each minus the reference, with paired intervals."""
    options = dict(draws=boot["draws"], seed=boot["seed"])
    frames = [b.assign(**{m: risk_score(c[i]) for m, c in curves.items()}) for i, b in enumerate(blocks)]
    c = {week: c_index_draws(frames, list(curves), same_week=week, **options) for week in (False, True)}
    out = []
    for m, s in curves.items():
        row = {**label, "model": m, "rows": sum(map(len, blocks)), "breakdowns_by_day_30": int(sum(b["event"].sum() for b in blocks)),
               "ibs": float(np.mean([ibs(x, b["time"], b["event"]) for x, b in zip(s, blocks)]))}
        if m != REFERENCE:
            d = ibs_difference(blocks, s, curves[REFERENCE], **options)
            row |= {"ibs_minus_reference": d["difference"], "ibs_low": d["low"], "ibs_high": d["high"]}
        for week, n in ((False, "c"), (True, "c_same_week")):
            v = c[week]
            row |= {n: v[m][0], **dict(zip((f"{n}_low", f"{n}_high"), interval(v[m][1:])))}
            if m != REFERENCE:
                row |= {f"{n}_minus_reference": v[m][0] - v[REFERENCE][0],
                        **dict(zip((f"{n}_minus_low", f"{n}_minus_high"), interval(v[m][1:] - v[REFERENCE][1:])))}
        out.append(row)
    return pd.DataFrame(out)


def select(table: pd.DataFrame, rules: dict) -> dict:
    """The committed rule: a model must be clearly better than the reference, or the reference is kept."""
    t = table[(table["model"] != REFERENCE) & (table["model"] != DIAGNOSTIC)].set_index("model")
    adds = (t["ibs_minus_reference"] < -rules["min_improvement"]) & (t["ibs_high"] < 0)
    chosen = t.loc[adds, "ibs"].idxmin() if adds.any() else REFERENCE
    return {"adds_something": {m: bool(v) for m, v in adds.items()}, "selected": chosen}


def daily(blocks: Sequence[pd.DataFrame], s: Sequence[np.ndarray], **label) -> pd.DataFrame:
    """Mean forecast and observed share per day, mean over folds."""
    forecast = np.mean([1 - x.mean(axis=0) for x in s], axis=0)
    observed = np.mean([happened(b["time"], b["event"]).mean(axis=0) for b in blocks], axis=0)
    return pd.DataFrame({**label, "day": DAYS, "forecast": forecast, "observed": observed, "gap": forecast - observed})


def medians(blocks: Sequence[pd.DataFrame], s: Sequence[np.ndarray], rules: dict) -> pd.DataFrame:
    """Rows with a median within 30 days: forecast and observed share with a breakdown by that day."""
    b, x = pd.concat(blocks, ignore_index=True), np.vstack(s)
    m = median_day(x)
    has = m > 0
    forecast = np.where(has, 1 - x[np.arange(len(x)), np.maximum(m, 1) - 1], np.nan)
    observed = np.where(has, b["event"] & (b["time"] <= m), np.nan)
    out, need = [], rules["group_counts_if"]
    for name, keep, limit in [("all", has, rules["overall_within"]),
                              *((f"{lo}-{hi}", (m >= lo) & (m <= hi), rules["every_group_within"]) for lo, hi in rules["groups"])]:
        n, machines = int(keep.sum()), int(b.loc[keep, "machine_id"].nunique())
        counts = name == "all" or (n >= need["min_rows"] and machines >= need["min_machines"])
        f, o = (float(forecast[keep].mean()), float(observed[keep].mean())) if n else (None, None)
        out.append({"median_day": name, "rows": n, "machines": machines, "forecast": f, "observed": o, "judged": counts,
                    "ok": bool(abs(f - o) <= limit) if counts else None})
    out.append({"median_day": "more than 30", "rows": int((~has).sum()), "machines": int(b.loc[~has, "machine_id"].nunique()),
                "forecast": float(1 - x[~has, -1].mean()) if (~has).any() else None, "observed": float(b.loc[~has, "event"].mean()) if (~has).any() else None,
                "judged": False, "ok": None})
    return pd.DataFrame(out)


def risk_groups(blocks: Sequence[pd.DataFrame], s: Sequence[np.ndarray], groups: int = 4, **label) -> pd.DataFrame:
    """Figure 1: rows in four equal groups by 30-day risk; forecast curve and observed curve of each."""
    b, x = pd.concat(blocks, ignore_index=True), np.vstack(s)
    y = happened(b["time"], b["event"])
    return pd.concat([pd.DataFrame({**label, "group": g + 1, "rows": len(i), "day": DAYS, "forecast": x[i].mean(axis=0), "observed": 1 - y[i].mean(axis=0)})
                      for g, i in enumerate(np.array_split(np.argsort(1 - x[:, -1], kind="stable"), groups))], ignore_index=True)


def examples(block: pd.DataFrame, s: np.ndarray) -> pd.DataFrame:
    """Figure 2: the last evaluation week's machines with the highest, upper-quartile, median and lowest risk."""
    i = np.flatnonzero(block["landmark"] == block["landmark"].max())
    i = i[np.argsort(-(1 - s[i, -1]), kind="stable")]
    pick = {"highest": 0, "upper quartile": round((len(i) - 1) * 0.25), "median": round((len(i) - 1) * 0.5), "lowest": len(i) - 1}
    return pd.concat([pd.DataFrame({"example": n, "machine_id": block["machine_id"].iloc[i[k]], "landmark": str(block["landmark"].iloc[i[k]].date()),
                                    "day": np.arange(31), "s": np.r_[1.0, s[i[k]]], "median_day": int(median_day(s[[i[k]]])[0])})
                      for n, k in pick.items()], ignore_index=True)


def stronger_cox(alpha: float, runs: Path, datasets: Path, prefix: str, results: Path) -> pd.DataFrame:
    """Added after the results: would a penalty stronger than the committed grid have changed the answer?"""
    protocol, boot = load_protocol(), load_rules()["metrics"]["uncertainty"]
    cell = load_cell(*primary(), runs, datasets, prefix, results)[0]
    name, fset = f"{prefix}_{cell.preset}_s{protocol.development_seed}", cell.feature_set
    table = load_table(Path(datasets) / name, False)[0]
    records, breakdowns = recorded(Path(runs) / name, Path(datasets) / name)
    ends = records.machines.set_index(records.machines["machine_id"].astype(str))["records_end"]
    curves = []
    for fold in protocol.folds:
        m = SurvivalModel("cox", {"alpha": alpha}, fset).fit(table, fitting_rows(protocol, table, fold, fset), cut(fold_outcome(table, fold, breakdowns, ends)))
        m.calibrate(table, stages_of(protocol, table, fold, "calibration", fset))
        curves.append(m.predict(table[protocol.block_rows(table, fold, "evaluation", fset, HORIZONS[-1])]))
    d = ibs_difference(cell.blocks, curves, cell.curves[REFERENCE], draws=boot["draws"], seed=boot["seed"])
    return pd.DataFrame([{"alpha": alpha, "ibs": float(np.mean([ibs(x, b["time"], b["event"]) for x, b in zip(curves, cell.blocks)])),
                          "ibs_minus_reference": d["difference"], "ibs_low": d["low"], "ibs_high": d["high"]}])


def gap_tables(run: Path, dataset: Path, rules: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descriptive: gap from one recorded breakdown to the next, by machine type."""
    records, breakdowns = recorded(run, dataset)
    last, days = rules["max_days"], np.arange(rules["max_days"] + 1)
    g = gaps(breakdowns, records.machines, rules["events_before"])
    machines = records.machines.assign(machine_id=records.machines["machine_id"].astype(str))
    machines = machines[machines["records_start"] < pd.Timestamp(rules["events_before"])]
    names = np.sort(machines["machine_id"].to_numpy(dtype=str))
    boot = load_rules()["metrics"]["uncertainty"]
    weights = machine_draws(names, boot["draws"], boot["seed"])
    curves, table = [], []
    for kind in ["all types", *sorted(machines["machine_type"].unique())]:
        d = g if kind == "all types" else g[g["machine_type"] == kind]
        time, event = d["gap"].to_numpy(dtype=int), d["event"].to_numpy(dtype=bool)
        s = kaplan_meier(time, event, last, first=0)
        draws = kaplan_meier(time, event, last, weights[:, np.searchsorted(names, d["machine_id"].to_numpy(dtype=str))], first=0)
        low, high = np.quantile(draws, [0.025, 0.975], axis=0)
        curves.append(pd.DataFrame({"machine_type": kind, "day": days, "s": s, "low": low, "high": high}))
        first = lambda x: np.where((x <= 0.5).any(axis=-1), (x <= 0.5).argmax(axis=-1), last + 1)  # noqa: E731
        m = np.quantile(first(draws), [0.025, 0.975], method="nearest")
        under = machines if kind == "all types" else machines[machines["machine_type"] == kind]
        table.append({"machine_type": kind, "machines": len(under), "machines_without_breakdown": int((~under["machine_id"].isin(d["machine_id"])).sum()),
                      "gaps": len(d), "censored": int((~event).sum()), "censored_share": float((~event).mean()),
                      "same_day": int((event & (time == 0)).sum()), "longer_than_180": int((time > last).sum()),
                      "median": int(first(s)), "median_low": int(m[0]), "median_high": int(m[1]),
                      "s_30": float(s[30]), "s_90": float(s[90]), "s_180": float(s[180])})
    return pd.concat(curves, ignore_index=True), pd.DataFrame(table)


def score_cell(preset: str, fset: str, runs: Path, datasets: Path, prefix: str, results: Path) -> dict:
    """Every score of one cell. True labels only for the primary feature set."""
    protocol, boot = load_protocol(), load_rules()["metrics"]["uncertainty"]
    cell, files = load_cell(preset, fset, runs, datasets, prefix, results)
    label = {"preset": preset, "feature_set": fset, "labels": "recorded", "calibrated": True, "rows_used": "all"}
    out = {"cell": cell, "files": files, "scores": [score(cell.blocks, cell.curves, boot, label)], "true": [], "true_daily": []}
    if (preset, fset) == primary():
        out["scores"].append(score(cell.blocks, cell.raw, boot, {**label, "calibrated": False}))
        open_ = [~b["closure_30"].astype(bool).to_numpy() for b in cell.blocks]
        out["scores"].append(score([b[k] for b, k in zip(cell.blocks, open_)], {m: [x[k] for x, k in zip(v, open_)] for m, v in cell.curves.items()},
                                   boot, {**label, "rows_used": "no closure in the 30 days"}))
    if fset != primary()[1]:
        return out
    # true labels, before and after the correction with c from a 4-week audit
    name = f"{prefix}_{preset}_s{protocol.development_seed}"
    book, table = true_breakdowns(Path(runs) / name), load_table(Path(datasets) / name, True)[0]
    records = recorded(Path(runs) / name, Path(datasets) / name)[0]
    ends = records.machines.set_index(records.machines["machine_id"].astype(str))["records_end"]
    truth, cs = [], []
    for fold, b in zip(protocol.folds, cell.blocks):
        full = fold_outcome(table, fold, book, ends)
        check_against_labels(table, full, "_true")
        keep = protocol.block_rows(table, fold, "evaluation", fset, HORIZONS[-1])
        truth.append(b.drop(columns=["time", "event"]).join(cut(full[keep].astype({"time": int, "event": bool})).reset_index(drop=True)))
        cs.append(logged_share(book, *audit_window(fold.evaluation.start, 4))[0])
    fixed = [corrected(x, c) for x, c in zip(cell.curves[REFERENCE], cs)]
    curves = {**{m: v for m, v in cell.curves.items() if m != DIAGNOSTIC}, "shrunk_rate, corrected": fixed}
    out["true"].append(score(truth, curves, boot, {**label, "labels": "true"}).assign(audit_c=float(np.mean(cs))))
    out["true_daily"] = [daily(truth, v, preset=preset, correction=n) for n, v in (("before", cell.curves[REFERENCE]), ("after", fixed))]
    return out


def in_order(tasks: Sequence[tuple[Callable, tuple]], workers: int) -> list:
    """Results in the order of the tasks, whatever the number of worker processes."""
    if workers == 1:
        return [f(*a) for f, a in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(f, *a) for f, a in tasks]
        try:
            return [f.result() for f in futures]
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def evaluate(runs: Path, datasets: Path, prefix: str, results: Path, workers: int = 1) -> tuple[dict, dict]:
    protocol, rules = load_protocol(), load_rules()
    boot, out, hashes = rules["metrics"]["uncertainty"], {}, {}
    common, where = (runs, datasets, prefix, results), cells()
    done = in_order([*((score_cell, (*c, *common)) for c in where), *((stronger_cox, (a, *common)) for a in STRONGER)], workers)
    scored, stronger = done[:len(where)], done[len(where):]
    scores, true_scores, true_daily = ([t for s in scored for t in s[k]] for k in ("scores", "true", "true_daily"))
    for s in scored:
        hashes |= s["files"]
    main = scored[where.index(primary())]["cell"]
    notes = main.records
    table = pd.concat(scores, ignore_index=True)
    own = table[(table["preset"] == primary()[0]) & (table["feature_set"] == primary()[1]) & table["calibrated"] & (table["rows_used"] == "all")]
    choice = select(own, rules["selection"])
    chosen = main.curves[choice["selected"]]
    day = pd.concat([daily(main.blocks, v, model=m) for m, v in main.curves.items()], ignore_index=True)
    med = medians(main.blocks, chosen, rules["app"]["median"])
    per_stage = ibs_difference(main.blocks, main.curves[DIAGNOSTIC], main.curves["cox"], draws=boot["draws"], seed=boot["seed"])
    diagnostic = own.set_index("model").loc[DIAGNOSTIC]
    folds = [f.name for f in protocol.folds]
    choice |= {
        "largest_daily_gap": float(day.loc[day["model"] == choice["selected"], "gap"].abs().max()),
        "show_curve": bool(day.loc[day["model"] == choice["selected"], "gap"].abs().max() <= rules["app"]["curve"]["max_gap"]),
        "show_median": bool(med.loc[med["judged"], "ok"].astype(bool).all()),
        "per_stage_minus_cox": per_stage, "hazards_failure_matters": bool(per_stage["difference"] < -0.001),
        "per_stage_would_be_selected": bool(diagnostic["ibs_minus_reference"] < -rules["selection"]["min_improvement"] and diagnostic["ibs_high"] < 0)}
    ph = pd.concat([pd.DataFrame(notes["cox", f]["proportional_hazards"]).assign(fold=f) for f in folds], ignore_index=True)
    ratios = pd.DataFrame([{"fold": f, "feature": k, "all_days": np.exp(v), **{f"days_{a}": float(np.exp(c[k])) for a, c in
                            zip(("1_7", "8_14", "15_30"), notes[DIAGNOSTIC, f]["coefficients"]) if k in c}}
                           for f in folds for k, v in notes["cox", f]["coefficients"][0].items()])
    settings = pd.DataFrame([{"model": m, "fold": f, "settings": json.dumps(n["settings"]), "training_rows": n["training_rows"], "rows": n["rows"],
                              **{f"slope_{h}": n["calibration"][str(h)]["slope"] for h in HORIZONS}} for (m, f), n in notes.items()])
    per_fold = pd.DataFrame([{"model": m, "fold": f, "rows": len(b), "machines": b["machine_id"].nunique(), "breakdowns_by_day_30": int(b["event"].sum()),
                              "ibs": ibs(x, b["time"], b["event"])} for m, v in main.curves.items() for f, b, x in zip(folds, main.blocks, v)])
    name = f"{prefix}_{primary()[0]}_s{protocol.development_seed}"
    gap_curves, gap_table = gap_tables(Path(runs) / name, Path(datasets) / name, rules["gaps"])
    out["choice"] = choice
    out["tables"] = {"scores": table, "scores_true": pd.concat(true_scores, ignore_index=True), "per_fold": per_fold, "settings": settings,
                     "daily": day, "daily_true": pd.concat(true_daily, ignore_index=True), "medians": med,
                     "risk_groups": pd.concat([risk_groups(main.blocks, main.curves[m], model=m) for m in MODELS], ignore_index=True),
                     "examples": examples(main.blocks[-1], chosen[-1]), "proportional_hazards": ph, "hazard_ratios": ratios,
                     "gaps": gap_table, "gap_curves": gap_curves,
                     "stronger_cox": pd.concat(stronger, ignore_index=True)}
    return out, hashes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m survival.evaluate", description="Score the survival curves (SIMULATED).")
    for a in ("runs", "datasets", "results", "out"):
        ap.add_argument(f"--{a}", required=True, type=Path)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    try:
        require_committed()
        args.out.mkdir(parents=True, exist_ok=True)  # before the work, so that finished results can always be saved
        out, hashes = evaluate(args.runs, args.datasets, args.prefix, args.results, args.workers)
    except (SurvivalError, RunError, RecordsError, TruthError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    saved = {"simulated": True, "choice": out["choice"],
             "tables": {k: json.loads(t.to_json(orient="records", double_precision=15)) for k, t in out["tables"].items()}}
    (args.out / "results.json").write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8", newline="\n")
    long = pd.concat([t.astype(object).assign(table=k) for k, t in out["tables"].items()], ignore_index=True)
    long[["table", *(c for c in long if c != "table")]].assign(data="SIMULATED").to_csv(
        args.out / "numbers.csv", index=False, float_format="%.8g", lineterminator="\n")
    from importlib.metadata import version
    manifest = {"simulated": True, "protocol": load_protocol().sha256, "rules": load_rules()["sha256"], "code": code_hash(),
                "results": sha256(args.out / "results.json"), "data": hashes,
                "environment": {**environment(), "scikit-survival": version("scikit-survival"), "matplotlib": version("matplotlib")}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.out / 'results.json'}; selected: {out['choice']['selected']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
