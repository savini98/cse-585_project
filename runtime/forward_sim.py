"""CPUForwardSim: advance a county's world ensemble from day t for P days with the closures the regional
agent chose and the county's true parameters.

The world is an ensemble of N parallel realisations (N=30 by default). Realisation i always continues its
own trajectory with random stream i (cf_iter=i), so the ensemble is reproducible and every world keeps
its own state. The reported cases passed back to the government are the ensemble mean; the government's
CF forecasts start from world 0. All N worlds of one county run in one task on one CPU worker.
"""
import time

import numpy as np

from .sim_engine import CountySimulator


def _summarise(cs, states, t0, t1):
    daily = np.stack([cs.daily_cases(st)[t0:t1].detach().cpu().numpy() for st in states])   # [N, days]
    stages = [cs.stage_counts(st) for st in states]
    mean_stages = {k: float(np.mean([s[k] for s in stages])) for k in stages[0]}
    return daily, mean_stages


class CPUForwardSim:
    @staticmethod
    def step(cs: CountySimulator, truth_params, worlds_in, t, period, school_closed, work_closed, worlds_out,
             n_worlds=30):
        t0 = time.time()
        period = min(period, cs.num_steps - t)
        sched = {d: (int(school_closed), int(work_closed)) for d in range(t, t + period)}
        cs.set_params(truth_params, counterfactual=True)
        prev = CountySimulator.load_worlds(worlds_in) if worlds_in else None
        if prev is not None and len(prev) != n_worlds:
            raise ValueError(f"{worlds_in} has {len(prev)} worlds, expected {n_worlds}")
        states, compacts = [], []
        for i in range(n_worlds):
            start = cs.restore_compact(prev[i]) if prev is not None else cs.restore_initial()
            st = cs.run(start, t, period, cf_type=7, cf_iter=i, schedule=sched)
            compacts.append(cs.compact(st))
            states.append({"environment": {"daily_infected": st["environment"]["daily_infected"]},
                           "agents": {"citizens": {"disease_stage": st["agents"]["citizens"]["disease_stage"]}}})
        cs.save_worlds(compacts, worlds_out)
        daily, stages = _summarise(cs, states, t, t + period)
        return {"t_end": t + period, "ckpt": worlds_out, "n_worlds": n_worlds,
                "daily_cases": {int(t + j): float(c) for j, c in enumerate(daily.mean(0))},
                "daily_cases_sd": {int(t + j): float(c) for j, c in enumerate(daily.std(0))},
                "stage_counts": stages, "sim_s": time.time() - t0}

    @staticmethod
    def warmup(cs: CountySimulator, truth_params, t_end, worlds_out, n_worlds=30):
        """Untimed setup: every world runs the factual closures from day 0 to t_end."""
        cs.set_params(truth_params, counterfactual=True)
        states, compacts = [], []
        for i in range(n_worlds):
            st = cs.run(cs.restore_initial(), 0, t_end, cf_type=7, cf_iter=i)
            compacts.append(cs.compact(st))
            states.append({"environment": {"daily_infected": st["environment"]["daily_infected"]},
                           "agents": {"citizens": {"disease_stage": st["agents"]["citizens"]["disease_stage"]}}})
        cs.save_worlds(compacts, worlds_out)
        daily, stages = _summarise(cs, states, 0, t_end)
        return {"t_end": t_end, "ckpt": worlds_out, "n_worlds": n_worlds,
                "daily_cases": {int(j): float(c) for j, c in enumerate(daily.mean(0))},
                "daily_cases_sd": {int(j): float(c) for j, c in enumerate(daily.std(0))},
                "stage_counts": stages}
