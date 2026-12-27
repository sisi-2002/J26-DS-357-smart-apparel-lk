"""The committed protocol: blocks, purge rule, reserved seeds and declared choices."""
import copy
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
import yaml

from dataset.calendars import load_calendar
from dataset.protocol import (
    DEFAULT_PROTOCOL,
    ProtocolError,
    ReservedSeedError,
    common_rows,
    factory_feature_set,
    load_protocol,
    parse_protocol,
    refuse_reserved_seed,
)

REBUILD = Path(__file__).resolve().parents[2]
P = load_protocol()
WEEKS = pd.Series(pd.date_range(P.first_landmark, "2026-02-01", freq=f"{P.step_days}D"))


@pytest.fixture
def raw():
    return copy.deepcopy(yaml.safe_load(DEFAULT_PROTOCOL.read_text(encoding="utf-8")))


def test_folds_are_the_agreed_quarters():
    q = {"2024Q2": (date(2024, 4, 1), date(2024, 6, 30)), "2024Q3": (date(2024, 7, 1), date(2024, 9, 30)),
         "2024Q4": (date(2024, 10, 1), date(2024, 12, 31)), "2025Q1": (date(2025, 1, 1), date(2025, 3, 31)),
         "2025Q2": (date(2025, 4, 1), date(2025, 6, 30))}
    names = list(q)
    assert len(P.folds) == 4
    for i, fold in enumerate(P.folds):
        assert (fold.calibration.start, fold.calibration.end) == q[names[i]]
        assert (fold.evaluation.start, fold.evaluation.end) == q[names[i + 1]]
        assert fold.train.start == date(2023, 1, 1)
    assert (P.final.evaluation.start, P.final.evaluation.end) == (date(2025, 7, 1), date(2025, 12, 31))
    assert (P.final.calibration.start, P.final.calibration.end) == q["2025Q2"]
    assert P.development_end == date(2025, 6, 30)


def test_landmarks_are_mondays():
    assert P.first_landmark.weekday() == 0 and P.step_days == 7


@pytest.mark.parametrize("fold", [*P.folds, P.final], ids=lambda f: f.name)
def test_no_label_window_crosses_a_block(fold):
    block = fold.assign(WEEKS)
    spans = {}
    for name in ("train", "calibration", "evaluation"):
        t = WEEKS[(block == name).fillna(False)]
        assert len(t) > 0
        spans[name] = (t.min(), t.max() + pd.Timedelta(days=30))  # first label day, first day after the last window
        b = getattr(fold, name)
        assert t.min() >= pd.Timestamp(b.start) and spans[name][1] <= pd.Timestamp(b.end) + pd.Timedelta(days=1)
    assert spans["train"][1] <= spans["calibration"][0] and spans["calibration"][1] <= spans["evaluation"][0]


def test_purge_boundary():
    fold = P.folds[0]  # training ends 2024-03-31
    t = pd.Series(pd.to_datetime(["2024-03-02", "2024-03-03", "2024-04-01"]))  # 03-02 + 29 days = 03-31
    assert fold.assign(t).tolist()[0] == "train"
    assert pd.isna(fold.assign(t)[1]) and fold.assign(t)[2] == "calibration"


@pytest.mark.parametrize("change, message", [
    (lambda r: r["folds"][0].update(calibration=[date(2024, 3, 1), date(2024, 6, 30)]), "overlap"),
    (lambda r: r["folds"][1].update(evaluation=[date(2024, 10, 1), date(2024, 9, 1)]), "ends before"),
    (lambda r: r["final"].update(calibration=[date(2025, 4, 1), date(2025, 5, 31)],
                                 evaluation=[date(2025, 6, 1), date(2025, 12, 31)]), "overlaps a development fold"),
    (lambda r: r["data"].update(reserved_seeds=[42, 910101]), "development seed"),
    (lambda r: r["data"].update(development_end=date(2025, 12, 31)), "development_end"),
    (lambda r: r["eligibility"]["by_source"].update(factory="any"), "per_horizon"),
    (lambda r: r["fitting_row_rules"]["breakdown_only_nocal"].update(exclude_closure_windows_from=["evaluation"]),
     "only train and calibration"),
    (lambda r: r["fitting_row_rules"].update(other={"exclude_closure_windows_from": []}), "unknown feature set"),
])
def test_bad_protocols_are_rejected(raw, change, message):
    change(raw)
    with pytest.raises(ProtocolError, match=message):
        parse_protocol(raw)


def test_declared_choices(raw):
    assert raw["selection"]["labels"] == "recorded" and raw["selection"]["probabilities"] == "calibrated"
    assert raw["selection"]["cell"] == {"preset": "factory_like", "feature_set": "breakdown_only"}
    assert raw["comparisons_between_presets"]["evaluate_on"] == "true_labels"
    assert "IMPOSSIBLE IN A REAL FACTORY" in raw["comparisons_between_presets"]["diagnostic"]["status"]
    assert P.eligibility_mode("factory") == "per_horizon" and P.eligibility_mode("simulated") == "shared"
    assert factory_feature_set(False) == "breakdown_only_nocal" and factory_feature_set(True) == "breakdown_only"


# ----------------------------------------------------------------- rows for fitting


def label_rows():
    cal = load_calendar(P.simulated_calendar)
    out = pd.DataFrame({"landmark": WEEKS[WEEKS <= "2025-12-29"]})
    for h in (7, 14, 30):
        out[f"eligible_{h}"], out[f"closure_{h}"] = True, cal.has_closure(out["landmark"], h)
    return out


def dates(rows, fold, block, feature_set, h):
    return set(rows.landmark[P.block_rows(rows, fold, block, feature_set, h)].dt.strftime("%Y-%m-%d"))


def test_only_nocal_fitting_leaves_out_closure_windows_per_horizon():
    rows = label_rows()
    left_out = {}
    for fold in [*P.folds, P.final]:
        for block in ("train", "calibration", "evaluation"):
            for h in (7, 14, 30):
                every = dates(rows, fold, block, "breakdown_only", h)
                assert every == dates(rows, fold, block, "full", h)
                assert every == set(rows.landmark[(fold.assign(rows.landmark) == block).fillna(False)].dt.strftime("%Y-%m-%d"))
                left_out[fold.name, block, h] = every - dates(rows, fold, block, "breakdown_only_nocal", h)
    assert not any(gone for (_, block, _), gone in left_out.items() if block == "evaluation")
    april_2025 = {"2025-04-07", "2025-04-14"}  # closure 13 to 19 April
    assert all(left_out["FINAL", "calibration", h] == april_2025 for h in (7, 14, 30))
    # Closure 24 to 31 December 2024 is out of reach of the 7- and 14-day windows in F3's calibration block.
    assert left_out["F3", "calibration", 7] == left_out["F3", "calibration", 14] == set()
    assert left_out["F3", "calibration", 30] == {"2024-11-25", "2024-12-02"}
    # A week is left out only for the horizons whose own window reaches the closure.
    assert "2024-04-01" not in left_out["F1", "calibration", 7] and "2024-04-01" in left_out["F1", "calibration", 14]


def test_reason_for_the_amendment():
    rows = label_rows()
    test = rows[P.block_rows(rows, P.final, "evaluation", "breakdown_only_nocal", 30)]
    assert [int(test[f"closure_{h}"].sum()) for h in (7, 14, 30)] == [0, 0, 1] and len(test) == 22


def test_block_rows_respects_eligibility_and_needs_a_calendar():
    rows = label_rows()
    rows["eligible_30"] = False
    assert not P.block_rows(rows, P.folds[0], "train", "breakdown_only", 30).any()
    assert P.block_rows(rows, P.folds[0], "train", "breakdown_only", 7).any()
    rows["closure_7"] = pd.NA
    with pytest.raises(ProtocolError, match="no calendar"):
        P.block_rows(rows, P.folds[0], "train", "breakdown_only_nocal", 7)
    assert P.block_rows(rows, P.folds[0], "evaluation", "breakdown_only_nocal", 7).any()
    with pytest.raises(ProtocolError, match="unknown feature set"):
        P.block_rows(rows, P.folds[0], "train", "breakdown_only_nocall", 7)


# ----------------------------------------------------------------- reserved seeds


def test_reserved_seeds_are_refused():
    assert len(P.reserved_seeds) == 5
    for seed in P.reserved_seeds:
        with pytest.raises(ReservedSeedError, match="reserved for the final test"):
            refuse_reserved_seed(seed)
        refuse_reserved_seed(seed, final_evaluation=True)
    refuse_reserved_seed(P.development_seed)


def test_commands_refuse_reserved_seeds(tmp_path, capsys):
    from simulator.calibrate import main as calibrate
    from simulator.cli import main as simulate
    from simulator.review_pack import main as review

    config = str(REBUILD / "simulator" / "config" / "v1_calibrated.yaml")
    seed = str(P.reserved_seeds[0])
    out = tmp_path / "out"
    assert simulate(["--config", config, "--preset", "complete", "--seed", seed, "--out", str(out)]) == 2
    assert review(["--config", config, "--seed", seed, "--out", str(out)]) == 2
    assert calibrate(["--config", config, "--seed", seed, "--out", str(out)]) == 2
    assert capsys.readouterr().err.count("reserved for the final test") == 3
    assert not out.exists()


def test_reserved_seeds_appear_nowhere_else():
    for path in [*REBUILD.rglob("*.py"), *REBUILD.rglob("*.yaml")]:
        if path != DEFAULT_PROTOCOL and path != Path(__file__) and "runs" not in path.parts:
            text = path.read_text(encoding="utf-8")
            assert not [s for s in P.reserved_seeds if str(s) in text], path
    for folder in ("simulator/runs", "datasets"):
        for path in (REBUILD / folder).glob("*"):
            assert not [s for s in P.reserved_seeds if str(s) in path.name], path


def test_common_rows():
    a = pd.DataFrame({"machine_id": ["A", "A", "B"], "landmark": pd.to_datetime(["2024-01-01", "2024-01-08", "2024-01-01"])})
    b = a.iloc[[2, 1]].assign(extra=1)
    out = common_rows({"x": a, "y": b})
    assert out.values.tolist() == [["A", pd.Timestamp("2024-01-08")], ["B", pd.Timestamp("2024-01-01")]]
