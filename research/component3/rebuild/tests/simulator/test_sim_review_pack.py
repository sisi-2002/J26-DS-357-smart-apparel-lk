"""Expert review pack: coverage of assumptions, labelling, and the fixed history rule."""
import copy
import csv

import pytest
import yaml
from conftest import SMALL, V1_PATH

from simulator.config import load_config, parse_config
from simulator.engine import simulate_truth
from simulator.review_pack import histories_html, main, pick_histories, questionnaire_html, type_rates, write_pack
from simulator.review_questions import build_questions, modelling_reason, open_questions, unassigned

CALIBRATED = V1_PATH.with_name("v1_calibrated.yaml")
RATES = {"lockstitch": 1.0, "overlock": 1.2, "flatlock": 1.3, "other": 1.1}


@pytest.fixture(scope="module")
def cfg():
    return load_config(CALIBRATED, SMALL)


@pytest.fixture(scope="module")
def pack(cfg, tmp_path_factory):
    return write_pack(cfg, 42, tmp_path_factory.mktemp("pack"))


@pytest.mark.parametrize("path", [V1_PATH, CALIBRATED])
def test_every_assumption_is_assigned_exactly_once(path):
    config = load_config(path)
    questions = build_questions(config, RATES)
    assert unassigned(config, questions) == []
    paths = [p for q in questions for p in q.paths]
    assert len(paths) == len(set(paths))
    assert set(paths) <= set(config.sources)
    assert not [p for p in paths if modelling_reason(p)]


def test_unassigned_parameter_is_reported(cfg):
    questions = [q for q in build_questions(cfg, RATES) if "repair.rho_pm" not in q.paths]
    assert unassigned(cfg, questions) == ["repair.rho_pm"]


def test_main_part_is_short_and_starts_with_the_breakdown_rate(cfg):
    main_part = [q for q in build_questions(cfg, RATES) if q.section == "main"]
    assert 12 <= len(main_part) <= 15
    assert "calibration_targets.breakdowns_per_machine_month_point" in main_part[0].paths


def test_values_come_from_the_config():
    raw = yaml.safe_load(CALIBRATED.read_text(encoding="utf-8"))
    raw["repair"]["p_part_replaced"]["value"] = 0.42
    raw["durations"]["waiting_p90_min"]["value"] = 37.0
    text = questionnaire_html(build_questions(parse_config(raw), RATES))
    assert "42 out of 100" in text and "37 minutes" in text


def test_answered_questions_drop_out():
    raw = copy.deepcopy(yaml.safe_load(CALIBRATED.read_text(encoding="utf-8")))
    raw["repair"]["p_part_replaced"]["source"] = "expert:E01"
    config = parse_config(raw)
    questions = open_questions(config, build_questions(config, RATES))
    assert all("repair.p_part_replaced" not in q.paths for q in questions)


def test_every_file_is_labelled_simulated(pack):
    files = list(pack.iterdir())
    assert len(files) == 4 and pack.name.startswith("simulated_")
    for f in files:
        assert f.name.startswith("SIMULATED_")
        assert "SIMULATED" in f.read_text(encoding="utf-8-sig")


def test_answers_csv(pack):
    with open(pack / "SIMULATED_answers.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len({r["row_id"] for r in rows}) == len(rows)
    assert all(r["answer"] == r["estimate_usual"] == "" for r in rows)
    assert {r["part"] for r in rows} == {"main", "appendix", "records"}


def test_histories_show_every_true_breakdown_and_label_each_row(cfg):
    history = simulate_truth(cfg, 42)
    start, end, picks = pick_histories(history)
    assert len(set(picks.values())) == 3
    ev = history.events
    bd = ev[(ev.event_type == "breakdown") & (ev.timestamp >= start) & (ev.timestamp < end)]
    counts = bd.machine_id.value_counts()
    low, mid, high = (counts.get(picks[k], 0) for k in ("low", "middle", "high"))
    assert low <= mid <= high
    text, notes = histories_html(history)
    assert text.count('<td class="sim">SIMULATED</td>') == low + mid + high
    # The expert's sheet must not say which machine is low or high.
    assert "breakdown count" not in text and len(notes) == 3


def test_type_rates_cover_all_breakdowns(cfg):
    history = simulate_truth(cfg, 42)
    n = {t: (history.fleet.machine_type == t).sum() for t in type_rates(history)}
    months = 365 / 30.4375
    total = sum(r * n[t] * months for t, r in type_rates(history).items())
    assert total == pytest.approx((history.events.event_type == "breakdown").sum())


def test_command_refuses_uncalibrated_config_and_existing_folder(pack, cfg, tmp_path, capsys):
    assert main(["--config", str(V1_PATH), "--out", str(tmp_path)]) == 2
    assert "not calibrated" in capsys.readouterr().err
    with pytest.raises(FileExistsError):
        write_pack(cfg, 42, pack.parent)
    assert not list(tmp_path.iterdir())
