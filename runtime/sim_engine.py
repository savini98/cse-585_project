"""CountySimulator: one county's ABM (AgentTorch runner) on one device, with resumable stepping.

Import only inside a worker process whose ABM_CONFIG already points at a config with the right
`device` (constants.DEVICE is read once at import). See resources.worker_main.
"""
import importlib
import os

import numpy as np
import torch

import main as abm_main                      # exports run_settings env vars; seed helpers
import abm_nets
from agent_torch.core.executor import Executor
from agent_torch.core.dataloader import LoadPopulation
import covid_abm

NUM_WEEKS = 26


def clone_state(state, device=None):
    out = {}
    for k, v in state.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().clone() if device is None else v.detach().to(device).clone()
        elif isinstance(v, dict):
            out[k] = clone_state(v, device)
        else:
            out[k] = v          # static objects (network graph, ParameterDict) are shared, as in abm_nets
    return out


CKPT_KEYS = ("environment", "agents")

# The only state that changes during a run (checked 2026-11-21: every other agent/environment tensor
# stays equal to the initial state). A compact world checkpoint stores just these.
DYN_AGENT = ("disease_stage", "infected_time", "next_stage_time")
DYN_ENV = ("daily_infected", "daily_deaths")


def extract_ckpt(state):
    """The dynamic part of a state (environment + agent tensors, on CPU) plus the step it starts."""
    return {"current_step": int(state.get("current_step", 0)),
            **{k: clone_state(state[k], "cpu") for k in CKPT_KEYS}}


class CountySimulator:
    """Holds the runner (networks loaded once) for one county; every run starts from a given state."""

    def __init__(self, fips, base_seed=42):
        self.fips = fips
        self.seed = abm_main.seed_everything(base_seed, fips, phase=0, deterministic=True)
        pop_module = importlib.import_module(f"populations.pop{fips}")
        self.sim = Executor(covid_abm, pop_loader=LoadPopulation(pop_module))
        md = self.sim.config["simulation_metadata"]
        md["POPULATION"] = fips
        md["random_seed"] = self.seed
        md["metro_calibration_phase"] = 0
        self.burn_in = int(md.get("BURN_IN_DAYS", 0) or 0)
        self.num_steps = int(md["num_steps_per_episode"])
        self.n_agents = int(md["num_agents"])
        self.runner = self.sim._get_runner(self.sim.config)
        self.runner.init()
        self.runner.record_trajectory = False
        self.device = next((p.device for p in self.runner.parameters()), torch.device("cpu"))
        self.initial_state = clone_state(self.runner.state)
        names = [n for n, _ in self.runner.named_parameters()]
        self._set_R = abm_nets.map_and_replace_tensor(names[1])
        self._set_i0 = abm_nets.map_and_replace_tensor(names[3])
        self._set_k = abm_nets.map_and_replace_tensor(names[4])

    @property
    def md(self):
        return self.sim.config["simulation_metadata"]

    def restore(self, ckpt):
        """Full runner state = static parts of the initial state + the checkpoint's tensors."""
        st = clone_state(self.initial_state)
        for k in CKPT_KEYS:
            st[k] = clone_state(ckpt[k], self.device)
        return st

    @staticmethod
    def compact(state):
        a, e = state["agents"]["citizens"], state["environment"]
        c = {k: a[k].detach().cpu().clone() for k in DYN_AGENT}
        c["disease_stage"] = c["disease_stage"].to(torch.int8)      # small integer codes, exact
        c.update({k: e[k].detach().cpu().clone() for k in DYN_ENV})
        return c

    def restore_compact(self, c):
        st = clone_state(self.initial_state)
        a, e = st["agents"]["citizens"], st["environment"]
        for k in DYN_AGENT:
            a[k] = c[k].to(device=self.device, dtype=self.initial_state["agents"]["citizens"][k].dtype)
        for k in DYN_ENV:
            e[k] = c[k].to(device=self.device, dtype=self.initial_state["environment"][k].dtype)
        return st

    @staticmethod
    def save_worlds(compacts, path):
        tmp = path + ".tmp"
        torch.save({"worlds": compacts}, tmp)
        os.replace(tmp, path)

    @staticmethod
    def load_worlds(path):
        return torch.load(path, map_location="cpu", weights_only=True)["worlds"]

    def restore_initial(self):
        return clone_state(self.initial_state)

    @staticmethod
    def save_ckpt(state, path):
        tmp = path + ".tmp"
        torch.save(extract_ckpt(state), tmp)
        os.replace(tmp, path)

    @staticmethod
    def load_ckpt(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    def week_of(self, step):
        return min(max((step - self.burn_in) // 7, 0), NUM_WEEKS - 1)

    def set_params(self, params, counterfactual=True):
        """params: 28 values (26 weekly R_t, initial infected fraction, k) as array or [28,1] tensor."""
        if not torch.is_tensor(params):
            params = torch.tensor(np.asarray(params, dtype=float), dtype=torch.float, device=self.device)
        params = params.to(self.device)
        if params.ndim == 1:
            params = params[:, None]
        self._set_R(self.runner, counterfactual, params[:NUM_WEEKS], mode_calibrate=True)
        self._set_i0(self.runner, counterfactual, params[-2], mode_calibrate=True)
        self._set_k(self.runner, counterfactual, params[-1], mode_calibrate=True)

    def run(self, start_state, start_step, n_steps, *, cf_type=7, cf_iter=0, schedule=None,
            counterfactual=True):
        """Advance from `start_state` (state at the start of day start_step) for n_steps days.
        cf_type 7 = factual closures from intervention.csv, replaced by `schedule` {t: (school, occ)};
        1-4 = all open / school closed / work closed / all closed. Returns the final state."""
        md = self.md
        md["GENERATING_COUNTERFACTUAL"] = bool(counterfactual)
        md["COUNTERFACTUAL_TYPE"] = int(cf_type)
        md["_cf_iter"] = int(cf_iter)
        md["is_final_epoch"] = False
        md["RUNTIME_SCHEDULE"] = dict(schedule or {})
        s = (self.seed + cf_iter) % (2**31 - 1)
        torch.manual_seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)
        self.runner.state = start_state
        self.runner.state_trajectory = []
        self.runner.step(n_steps, start_step=start_step)
        return self.runner.state

    @staticmethod
    def daily_cases(state):
        return state["environment"]["daily_infected"]

    def stage_counts(self, state):
        """Agent counts per disease stage (S, E, I, R, V order follows the config's *_VAR codes)."""
        md = self.md
        st = state["agents"]["citizens"]["disease_stage"].detach().flatten().long().cpu()
        codes = {"S": md["SUSCEPTIBLE_VAR"], "E": md["EXPOSED_VAR"], "I": md["INFECTED_VAR"],
                 "R": md["RECOVERED_VAR"], "V": md["VACCINATED_VAR"]}
        return {k: int((st == c).sum()) for k, c in codes.items()}
