"""Small simulated runs shared by the dataset tests (SIMULATED DATA; not a conftest, see test imports)."""
from functools import lru_cache
from pathlib import Path

REBUILD = Path(__file__).resolve().parents[2]
V1 = REBUILD / "simulator" / "config" / "v1.yaml"
PRESETS = ("complete", "typical", "poor", "factory_like")
SEED = 7
SMALL = {"fleet.n_machines": 40, "fleet.n_lines": 4, "calendar.emitted_years": 2}
TEST_RENT = REBUILD / "tests" / "data" / "TEST_ONLY_rent_list.csv"
TEST_BOOK = REBUILD / "tests" / "data" / "TEST_ONLY_downtime_book.csv"
_folders: dict[str, Path] = {}


@lru_cache(maxsize=1)
def small_history():
    from simulator.config import load_config
    from simulator.engine import simulate_truth

    return simulate_truth(load_config(V1, SMALL), SEED, keep_state=True)


def small_runs(tmp_path_factory) -> dict[str, Path]:
    """One run folder per preset, written once per test session."""
    if not _folders:
        from simulator.output import SharedFiles, write_run
        from simulator.recording import record
        from simulator.truth import calibration_check, compute_true_risk

        history = small_history()
        risk = compute_true_risk(history)
        shared, check = SharedFiles(history, risk), calibration_check(history, risk)
        out = tmp_path_factory.mktemp("small_runs")
        for preset in PRESETS:
            run = record(history, history.config.recording.presets[preset])
            _folders[preset] = write_run(history, run, out, check=check, shared=shared)
    return _folders


def factory_import(out: Path) -> Path:
    """The made-up TEST factory example, imported into ``out``."""
    from adapters.factory import main

    assert main(["--rent-list", str(TEST_RENT), "--downtime-book", str(TEST_BOOK), "--book-start", "2024-01-01",
                 "--book-end", "2024-02-29", "--downtime-includes-wait", "yes", "--out", str(out)]) == 0
    return out
