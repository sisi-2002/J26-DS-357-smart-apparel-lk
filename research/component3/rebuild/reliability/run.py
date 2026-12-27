"""Run the committed reliability analysis on seed 42, folds F1 to F4. SIMULATED DATA.

    python -m reliability.run --runs simulator/runs --datasets datasets --prefix simulated_v1_calibrated \
        --results comparison/results --out reliability

Writes results.json, numbers.csv and manifest.json. Then: python -m reliability.report
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from comparison.candidates import CANDIDATES
from comparison.metrics import ece, paired_bootstrap
from comparison.run import RunError, environment, load_table, sha256
from comparison.hazard import stage_rows
from dataset.protocol import DEFAULT_PROTOCOL, HORIZONS, Protocol, ProtocolError, common_rows, is_committed, load_protocol
from dataset.records import read_records
from dataset.truth_labels import TruthError, true_breakdowns

from .correction import audit_window, correct, logged_share, repeated_audits
from .evidence import RawRate, evidence_test, holm, verdict
from .plan import FEATURE_SET, RECORDED, FoldFit, PlanError, fit_fold, load_plan, refit_saved, require_committed
from .ranges import coverage, likelihood_k, passes, risk_ranges
from .ranking import preset_minus_complete, ranking_verdict, top10_interval

OTHER_SEEDS = (1, 2, 3)  # bootstrap seeds of the added stability check in part D; never used for a verdict
KEYS = ["machine_id", "landmark"]
P = [f"p{h}" for h in HORIZONS]


def shares(books: dict[str, pd.DataFrame], protocol: Protocol, plan: dict) -> pd.DataFrame:
    """The share written down per preset and fold: exact, and from each audit just before evaluation."""
    out = []
    for preset, b in books.items():
        for fold in protocol.folds:
            c, n = logged_share(b, fold.train.start, fold.calibration.end)
            out.append({"preset": preset, "fold": fold.name, "source": "exact", "c": c, "breakdowns": n})
            for weeks in plan["audit_weeks"]:
                c, n = logged_share(b, *audit_window(fold.evaluation.start, weeks))
                out.append({"preset": preset, "fold": fold.name, "source": f"audit {weeks} weeks", "c": c, "breakdowns": n})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- A


def part_a(fits: dict[str, list[FoldFit]], c: pd.DataFrame, protocol: Protocol, plan: dict) -> dict:
    rules, boot = plan["A_ranges"], plan["bootstrap"]
    c = c.set_index(["preset", "fold", "source"])["c"]
    sources = ["none", "exact", *(f"audit {w} weeks" for w in plan["C_correction"]["audit_weeks"])]

    def cover(fitted: dict[str, list[FoldFit]], label: str) -> pd.DataFrame:
        tables = []
        for preset, parts in fitted.items():
            rows = pd.concat([f.rows for f in parts], ignore_index=True)
            per_fold = [risk_ranges(f.model, f.rows) for f in parts]
            for source in sources if preset != "complete" else ["none"]:
                share = [1.0 if source == "none" else c[preset, f.fold.name, source] for f in parts]
                ranges = {v: tuple(np.vstack([correct(r[v][i], s) for r, s in zip(per_fold, share)]) for i in (0, 1))
                          for v in per_fold[0]}
                tables.append(coverage(rows, ranges, rules, boot).assign(preset=preset, correction=source, k=label))
        return pd.concat(tables, ignore_index=True)

    def judge(t: pd.DataFrame) -> dict:
        pick = lambda p, s: t[(t.preset == p) & (t.correction == s)]  # noqa: E731
        return {"complete, no correction": passes(pick("complete", "none")), "factory_like, exact c": passes(pick("factory_like", "exact")),
                "factory_like, 4-week audit c": passes(pick("factory_like", "audit 4 weeks"))}

    out = {"coverage": cover(fits, "tuned for Brier"), "k": [], "verdict": {}}
    first = judge(out["coverage"])
    out["verdict"]["tuned for Brier"] = first
    for preset, parts in fits.items():
        for f in parts:
            out["k"].append({"preset": preset, "fold": f.fold.name, "k_tuned": f.model.model.k, "k_likelihood": None, "machines": None,
                             "at_limit": None, "min_slope": min(x["slope"] for x in f.model.calibration.values())})
    chosen = "tuned for Brier"
    if not (first["complete, no correction"] and first["factory_like, exact c"]):
        other, i = {}, 0
        for preset, parts in fits.items():
            other[preset] = []
            for f in parts:
                train = f.table.iloc[stage_rows(protocol, f.table, f.fold, "train", FEATURE_SET, RECORDED)[HORIZONS[0]]]
                found = likelihood_k(f.model, train, tuple(rules["alternative"]["limits"]))
                out["k"][i].update(k_likelihood=found["k"], machines=found["machines"], at_limit=found["at_limit"])
                other[preset].append(fit_fold(protocol, f.table, f.fold, found["k"]))
                i += 1
        t = cover(other, "likelihood")
        out["coverage"] = pd.concat([out["coverage"], t], ignore_index=True)
        out["verdict"]["likelihood"] = judge(t)
        chosen = "likelihood"
    v = out["verdict"][chosen]
    out["method_passes"] = v["complete, no correction"] and v["factory_like, exact c"]
    out["app_may_show_range"] = all(v.values())
    out["k"] = pd.DataFrame(out["k"])

    # How much of the forecast rate comes from the machine's own record, and the figure's data.
    widths, own = [], []
    for f in fits["factory_like"]:
        days = f.rows["days_observed"].to_numpy(dtype=float)
        own.append(pd.DataFrame({"days": days, "breakdowns": f.rows["ev_breakdowns_recorded"], "share": days / (days + f.model.model.k)}))
        for level, (low, high) in risk_ranges(f.model, f.rows).items():
            for j, h in enumerate(HORIZONS):
                d = pd.DataFrame({"machine_id": f.rows["machine_id"], "days": days, "level": level, "horizon": h, "width": (high - low)[:, j]})
                widths.append(d[~f.rows[f"closure_{h}"].astype(bool).to_numpy()])  # a closed factory narrows every range
    own, edges = pd.concat(own), [-1, *rules["days_bins"][1:], np.inf]
    labels = [f"over {a}" if b == np.inf else f"{a + 1 if a >= 0 else 0}-{b}" for a, b in zip(edges, edges[1:])]
    out["own_share"] = own.assign(bin=pd.cut(own.days, edges, labels=labels)).groupby("bin", observed=True).agg(
        rows=("days", "size"), median_days=("days", "median"), median_breakdowns=("breakdowns", "median"),
        median_share=("share", "median"), lowest_share=("share", "min"), highest_share=("share", "max")).reset_index()
    w = pd.concat(widths)
    w["days_from"] = (w["days"] // 60 * 60).astype(int)
    out["width"] = w.groupby(["level", "horizon", "days_from"]).agg(
        rows=("width", "size"), machines=("machine_id", "nunique"), median=("width", "median"), q25=("width", lambda x: x.quantile(0.25)),
        q75=("width", lambda x: x.quantile(0.75))).reset_index()
    return out


# --------------------------------------------------------------------------- B


def part_b(fits: dict[str, list[FoldFit]], protocol: Protocol, plan: dict) -> pd.DataFrame:
    rules, seed, main = plan["B_evidence"], plan["bootstrap"]["seed"], plan["B_evidence"]["main_family"]
    out = []
    for preset, parts in fits.items():
        rows = pd.concat([f.rows for f in parts], ignore_index=True)
        fold = np.concatenate([[f.fold.name] * len(f.rows) for f in parts])
        raw = []
        for f in parts:
            m = copy.copy(f.model)
            m.model = RawRate(0)
            m.model.type_rate, m.model.overall = f.model.model.type_rate, f.model.model.overall
            m.model.calendar, m.model.working_share = f.model.model.calendar, f.model.model.working_share
            days = f.table["days_observed"].to_numpy()
            m.calibrate(f.table, {h: i[days[i] > 0] for h, i in
                                  stage_rows(protocol, f.table, f.fold, "calibration", FEATURE_SET, RECORDED).items()})
            raw.append(m.predict(f.rows))
        forecasts = {"shrunk_rate": np.vstack([f.p for f in parts]), "raw rate (diagnostic)": np.vstack(raw)}
        evidence = {"days observed": np.log1p(rows["days_observed"].to_numpy(dtype=float)),
                    "recorded breakdowns": np.log1p(rows["bd_count_all"].fillna(0).to_numpy(dtype=float))}
        for model, p in forecasts.items():
            for j, h in enumerate(HORIZONS):
                keep = ((rows["days_observed"] > 0) & (rows[f"working_days_next_{h}"] > 0)).to_numpy()
                for name, e in evidence.items():
                    for labels, suffix in (("recorded", ""), ("true", "_true")):
                        for by_fold in (False, True):
                            wanted = preset == main["preset"] and labels == main["labels"] and not by_fold
                            t = evidence_test(p[keep, j], rows[f"y{h}{suffix}"].to_numpy(dtype=float)[keep], e[keep],
                                              rows["machine_id"].to_numpy(dtype=str)[keep], folds=fold[keep] if by_fold else None,
                                              draws=rules["effect_draws"] if wanted else 0, seed=seed)
                            out.append({"preset": preset, "model": model, "labels": labels, "fold_intercepts": by_fold, "E": name, "horizon": h, **t})
    out = pd.DataFrame(out).assign(p_adjusted=np.nan, verdict=None)  # filled for the main family only
    for model in out["model"].unique():
        i = out.index[(out.model == model) & (out.preset == main["preset"]) & (out.labels == main["labels"]) & ~out.fold_intercepts]
        out.loc[i, "p_adjusted"] = holm(out.loc[i, "p_value"])
        out.loc[i, "verdict"] = [verdict(r.p_adjusted, r.effect, r.effect_p95, rules) for r in out.loc[i].itertuples()]
    return out


# --------------------------------------------------------------------------- C


def on_common(parts: list[FoldFit], keys: pd.DataFrame) -> list[pd.DataFrame]:
    """Per fold: common rows with true and recorded labels and the forecasts p7, p14, p30."""
    out = []
    for f in parts:
        d = f.rows[[*KEYS, *(f"y{h}{s}" for h in HORIZONS for s in ("", "_true"))]].copy()
        d[P] = f.p
        out.append(d.merge(keys, on=KEYS, validate="one_to_one").sort_values(KEYS, ignore_index=True))
    return out


def summary(blocks: list[pd.DataFrame], column: str, y: str = "y{}_true") -> dict:
    """Mean over folds (and horizons): Brier, ECE and bias (forecast minus true rate)."""
    get = lambda d, c: d[c].to_numpy(dtype=float)  # noqa: E731
    out = {}
    for h in HORIZONS:
        t = [(get(d, column.format(h)), get(d, y.format(h))) for d in blocks]
        out[f"bias_{h}"] = float(np.mean([(p - o).mean() for p, o in t]))
        out[f"brier_{h}"] = float(np.mean([((p - o) ** 2).mean() for p, o in t]))
        out[f"ece_{h}"] = float(np.mean([ece(o, p) for p, o in t]))
    for m in ("brier", "ece"):
        out[m] = float(np.mean([out[f"{m}_{h}"] for h in HORIZONS]))
    out["mean_abs_bias"] = float(np.mean([abs(out[f"bias_{h}"]) for h in HORIZONS]))
    out["max_abs_bias"] = float(max(abs(out[f"bias_{h}"]) for h in HORIZONS))
    return out


def curve(blocks: list[pd.DataFrame], column: str, bins: int = 10) -> pd.DataFrame:
    """Calibration curve: groups of equal size by forecast, all folds together, true labels."""
    d, out = pd.concat(blocks, ignore_index=True), []
    for h in HORIZONS:
        p, y = d[column.format(h)].to_numpy(dtype=float), d[f"y{h}_true"].to_numpy(dtype=float)
        for g, i in enumerate(np.array_split(np.argsort(p, kind="stable"), bins)):
            out.append({"horizon": h, "group": g, "rows": len(i), "forecast": p[i].mean(), "observed": y[i].mean()})
    return pd.DataFrame(out)


def part_c(fits: dict[str, list[FoldFit]], c: pd.DataFrame, books: dict, machines: dict, keys: pd.DataFrame,
           protocol: Protocol, plan: dict) -> dict:
    rules, boot = plan["C_correction"], plan["bootstrap"]
    draws = dict(draws=boot["draws"], seed=boot["seed"])
    known = c.set_index(["preset", "fold", "source"])["c"]
    names, wrong = [f.name for f in protocol.folds], rules["wrong_c"]
    methods, sweep, curves, audits = [], [], [], []
    grid = np.round(np.arange(rules["sweep"]["from"], rules["sweep"]["to"] + 1e-9, rules["sweep"]["step"]), 2)
    for preset in ["complete", *rules["presets"]]:
        blocks = on_common(fits[preset], keys)
        base = summary(blocks, "p{}")
        curves.append(curve(blocks, "p{}").assign(preset=preset, forecast_type="before"))
        methods.append({"preset": preset, "method": "no correction", "c": 1.0, **base})
        if preset == "complete":
            todo = {f"c = {rules['unneeded']['c']:.2f} although nothing is missing": [rules["unneeded"]["c"]] * len(names)}
        else:
            exact = [known[preset, f, "exact"] for f in names]
            todo = {"exact c": exact, **{f"audit {w} weeks": [known[preset, f, f"audit {w} weeks"] for f in names] for w in rules["audit_weeks"]},
                    f"exact c + {wrong:.2f}": [min(x + wrong, 1.0) for x in exact], f"exact c - {wrong:.2f}": [x - wrong for x in exact]}
        for method, cs in todo.items():
            for d, x in zip(blocks, cs):
                d[[f"q{h}" for h in HORIZONS]] = correct(d[P].to_numpy(), x)
            s = summary(blocks, "q{}")
            ci = paired_bootstrap(blocks, "q{}", "p{}", "y{}_true", **draws)
            on_recorded = summary(blocks, "q{}", "y{}")["brier"] - summary(blocks, "p{}", "y{}")["brier"]
            worse = [w for w, bad in (("Brier", ci["low"] > 1e-12), ("bias", s["mean_abs_bias"] > base["mean_abs_bias"] + 1e-12)) if bad]
            methods.append({"preset": preset, "method": method, "c": float(np.mean(cs)), **s, "brier_change": ci["difference"],
                            "change_low": ci["low"], "change_high": ci["high"], "brier_change_on_recorded_labels": on_recorded,
                            "worse": " and ".join(worse),
                            "passes": bool(ci["high"] < 0 and s["max_abs_bias"] <= rules["pass"]["max_abs_bias"])})
            if method == "audit 4 weeks":
                curves.append(curve(blocks, "q{}").assign(preset=preset, forecast_type="after"))
        if preset == "complete":
            continue
        line = []
        for x in grid:
            for d in blocks:
                d[[f"q{h}" for h in HORIZONS]] = correct(d[P].to_numpy(), x)
            line.append(summary(blocks, "q{}")["brier"])
        line = np.array(line)
        sweep.append(pd.DataFrame({"preset": preset, "c": grid, "brier": line, "change": line - base["brier"]}))
        size = rules["audit_size"]
        for weeks in rules["audit_weeks"]:
            for people, n in (("whole floor", None), ("50 machines", 50)):
                a = repeated_audits(books[preset], machines[preset], weeks, repeats=size["repeats"], first=protocol.folds[0].train.start,
                                    before=protocol.folds[0].evaluation.start, size=n, seed=boot["seed"])
                change = np.interp(a["c"], grid, line - base["brier"])  # below the sweep's start, its first value is used
                none = (a["c"] >= 1).to_numpy()
                audits.append({"preset": preset, "weeks": weeks, "who": people, "median_breakdowns": float(a["breakdowns"].median()),
                               "machines": float(a["machines"].min()) if n else None,
                               "c_p5": float(a["c"].quantile(0.05)), "c_median": float(a["c"].median()), "c_p95": float(a["c"].quantile(0.95)),
                               "lowers_brier": float(((change < 0) & ~none).mean()), "changes_nothing": float(none.mean()),
                               "raises_brier": float(((change >= 0) & ~none).mean()), "below_sweep": int((a["c"] < grid[0]).sum())})
    return {"methods": pd.DataFrame(methods), "sweep": pd.concat(sweep, ignore_index=True), "audits": pd.DataFrame(audits),
            "curves": pd.concat(curves, ignore_index=True)}


# --------------------------------------------------------------------------- D


def part_d(fits: dict[str, list[FoldFit]], keys: pd.DataFrame, plan: dict) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    checks = []
    boot, base, tables, verdicts = plan["bootstrap"], on_common(fits["complete"], keys), [], {}
    for preset in plan["C_correction"]["presets"]:
        blocks = []
        for a, b in zip(on_common(fits[preset], keys), base):
            if not a[KEYS].equals(b[KEYS]):
                raise PlanError("the common rows of two presets do not line up")
            blocks.append(a[KEYS].assign(**{f"y{h}": b[f"y{h}_true"] for h in HORIZONS}, **{f"a{h}": a[f"p{h}"] for h in HORIZONS},
                                         **{f"b{h}": b[f"p{h}"] for h in HORIZONS}))
        t = preset_minus_complete(blocks, draws=boot["draws"], seed=boot["seed"])
        verdicts[preset] = ranking_verdict(t, plan["D_ranking_vs_probability"])
        tables.append(t.assign(preset_name=preset))
        for seed in OTHER_SEEDS:
            low, high = top10_interval(blocks, draws=boot["draws"], seed=seed)
            limit = plan["D_ranking_vs_probability"]["ranking_kept"]["top10_hits_interval_within"]
            checks.append({"preset": preset, "bootstrap_seed": seed, "low": low, "high": high, "inside": -limit < low and high < limit})
    return pd.concat(tables, ignore_index=True), verdicts, pd.DataFrame(checks)


# ---------------------------------------------------------------------------


def analyse(runs: Path, datasets: Path, prefix: str, results: Path, protocol: Protocol, plan: dict) -> tuple[dict, dict]:
    fits, books, machines, hashes = {}, {}, {}, {}
    for preset in protocol.presets:
        name = f"{prefix}_{preset}_s{protocol.development_seed}"
        table, files = load_table(Path(datasets) / name, True)
        fits[preset] = refit_saved(protocol, table, Path(results), preset)
        books[preset] = true_breakdowns(Path(runs) / name)
        machines[preset] = read_records(Path(runs) / name).machines
        hashes.update(files)
        for f in ("true_events.csv", "recording_log.csv"):
            hashes[f"{name}/ground_truth/{f}"] = sha256(Path(runs) / name / "ground_truth" / f)
    keys = pd.concat([common_rows({p: fits[p][i].rows for p in fits}) for i in range(len(protocol.folds))], ignore_index=True)
    c = shares(books, protocol, plan["C_correction"])
    out = {"c": c}
    for name, call in (("A", lambda: part_a(fits, c, protocol, plan)), ("B", lambda: part_b(fits, protocol, plan)),
                       ("C", lambda: part_c(fits, c, books, machines, keys, protocol, plan)), ("D", lambda: part_d(fits, keys, plan))):
        started = time.perf_counter()
        out[name] = call()
        print(f"part {name}: {time.perf_counter() - started:.0f} s", flush=True)
    out["common_rows"] = len(keys)
    return out, hashes


def tables_of(out: dict) -> dict[str, pd.DataFrame]:
    return {"c": out["c"], "A_coverage": out["A"]["coverage"], "A_k": out["A"]["k"], "A_own_share": out["A"]["own_share"],
            "A_width": out["A"]["width"], "B_evidence": out["B"], "C_methods": out["C"]["methods"], "C_sweep": out["C"]["sweep"],
            "C_audits": out["C"]["audits"], "C_curves": out["C"]["curves"], "D_ranking": out["D"][0], "D_seed_check": out["D"][2]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m reliability.run", description="Phase 7a reliability analysis (SIMULATED).")
    for name in ("runs", "datasets", "results", "out"):
        ap.add_argument(f"--{name}", required=True, type=Path)
    ap.add_argument("--prefix", required=True)
    args = ap.parse_args(argv)
    protocol, plan = load_protocol(), load_plan()
    try:
        require_committed()
        for path in (DEFAULT_PROTOCOL, CANDIDATES):
            if not is_committed(path):
                raise PlanError(f"{path.name} must be committed")
        out, hashes = analyse(args.runs, args.datasets, args.prefix, args.results, protocol, plan)
    except (PlanError, ProtocolError, RunError, TruthError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    tables = tables_of(out)
    saved = {"simulated": True, "common_rows": out["common_rows"],
             "A": {k: out["A"][k] for k in ("verdict", "method_passes", "app_may_show_range")}, "D": out["D"][1],
             "tables": {k: json.loads(t.to_json(orient="records", double_precision=15)) for k, t in tables.items()}}
    text = json.dumps(saved, indent=1) + "\n"
    (args.out / "results.json").write_text(text, encoding="utf-8", newline="\n")
    pd.concat([t.astype({c: object for c in t}).assign(table=k) for k, t in tables.items()], ignore_index=True).pipe(
        lambda d: d[["table", *(c for c in d if c != "table")]].assign(data="SIMULATED")).to_csv(
        args.out / "numbers.csv", index=False, float_format="%.8g", lineterminator="\n")
    manifest = {"simulated": True, "protocol": protocol.sha256, "candidates": sha256(CANDIDATES), "plan": plan["sha256"],
                "results": sha256(args.out / "results.json"), "data": hashes, "environment": environment()}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {args.out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
