"""Simulated machine fleet (SIMULATOR_SPEC §2)."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import timedelta

import numpy as np

from .config import MACHINE_TYPES, FleetParams
from .sim_calendar import SimCalendar


@dataclass(frozen=True)
class Fleet:
    machine_id: np.ndarray  # str, SIM-0001 ...
    line_index: np.ndarray  # int
    line_id: np.ndarray  # str, L01 ...
    machine_type: np.ndarray  # str
    age_years: np.ndarray  # age at the start of the emitted period
    install_date: np.ndarray  # datetime64[D]
    hours_per_day: np.ndarray
    frailty: np.ndarray
    criticality: np.ndarray  # str

    @property
    def n(self) -> int:
        return len(self.machine_id)


def criticality_for(types: np.ndarray, lines: np.ndarray, params: FleetParams) -> np.ndarray:
    counts = Counter(zip(lines.tolist(), types.tolist()))
    out = []
    for t, line in zip(types.tolist(), lines.tolist()):
        if counts[(line, t)] == 1 or t in params.criticality_high_types:
            out.append("high")
        elif t in params.criticality_medium_types:
            out.append("medium")
        else:
            out.append("low")
    return np.array(out, dtype=object)


def build_fleet(params: FleetParams, calendar: SimCalendar, rng: np.random.Generator) -> Fleet:
    n = params.n_machines
    # Draw order is fixed: types, ages, hours, frailty.
    types = rng.choice(np.array(MACHINE_TYPES, dtype=object), size=n,
                       p=[params.type_mix[t] for t in MACHINE_TYPES])
    ages = rng.uniform(params.age_years_min, params.age_years_max, size=n)
    hpd = np.round(np.clip(rng.normal(params.hpd_mean, params.hpd_sd, size=n), params.hpd_min, params.hpd_max), 2)
    frailty = rng.lognormal(mean=0.0, sigma=params.frailty_sigma, size=n)

    lines = np.arange(n) % params.n_lines
    width = max(2, len(str(params.n_lines)))
    install = np.array(
        [calendar.emitted_start - timedelta(days=int(round(a * 365.25))) for a in ages], dtype="datetime64[D]"
    )
    return Fleet(
        machine_id=np.array([f"SIM-{i + 1:04d}" for i in range(n)], dtype=object),
        line_index=lines,
        line_id=np.array([f"L{li + 1:0{width}d}" for li in lines], dtype=object),
        machine_type=types,
        age_years=ages,
        install_date=install,
        hours_per_day=hpd,
        frailty=frailty,
        criticality=criticality_for(types, lines, params),
    )
