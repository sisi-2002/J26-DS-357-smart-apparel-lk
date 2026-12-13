from pathlib import Path

import pytest
import yaml

V1_PATH = Path(__file__).resolve().parents[2] / "simulator" / "config" / "v1.yaml"

# Small and fast: 40 machines, 1 emitted year, 4 lines.
SMALL = {
    "fleet.n_machines": 40,
    "fleet.n_lines": 4,
    "calendar.emitted_years": 1,
}


@pytest.fixture
def v1_raw():
    return yaml.safe_load(V1_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def small_config():
    from simulator.config import load_config

    return load_config(V1_PATH, SMALL)
