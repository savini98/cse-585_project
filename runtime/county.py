"""CountyState: everything the orchestrator tracks about one region across cycles."""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class CountyState:
    fips: str
    n_agents: int
    truth_params: np.ndarray            # 28 values that drive the "world" (forward sim)
    observed_cases: np.ndarray          # real reported cases per observation day (used before first_day)
    t: int = 0                          # simulation day the world checkpoint is at
    ckpt_path: Optional[str] = None     # world state at the start of day t
    gov_params: Optional[np.ndarray] = None   # government's latest calibration (warm start)
    world_cases: dict = field(default_factory=dict)  # sim day -> reported cases (mean over the world ensemble)
    world_cases_sd: dict = field(default_factory=dict)  # sim day -> sd over the world ensemble
    decisions: list = field(default_factory=list)    # per cycle: directive, params, cf table
    stage_counts: list = field(default_factory=list)

    def cases_upto(self, t, burn_in):
        """Reported cases for observation days 0..t-burn_in-1: real data before the runtime took over,
        the world simulation's own reported cases after."""
        n = t - burn_in
        y = np.array(self.observed_cases[:n], dtype=float)
        if len(y) < n:
            y = np.r_[y, np.zeros(n - len(y))]
        for day, c in self.world_cases.items():
            if burn_in <= day < t:
                y[day - burn_in] = c
        return y
