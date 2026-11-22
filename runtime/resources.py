"""Worker processes (one per GPU, several CPU workers) and the pool that tracks which are free.

Each worker is a persistent process: it builds a CountySimulator per county once (networks loaded
once) and then executes tasks from its queue. GPU worker i also talks to the vLLM server on GPU i.
"""
import multiprocessing as mp
import os
import sys
import time
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def worker_main(wid, kind, dev_idx, spec, task_q, result_q):
    os.chdir(REPO)
    sys.path.insert(0, REPO)
    os.environ["ABM_CONFIG"] = spec["config_gpu"] if kind == "gpu" else spec["config_cpu"]
    if kind == "gpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(dev_idx)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch
    if kind == "cpu":
        torch.set_num_threads(spec["cpu_threads"])
    from runtime.sim_engine import CountySimulator
    from runtime.forward_sim import CPUForwardSim
    from runtime.gov_agent import GovernmentAgent
    from runtime.regional_agent import RegionalAgent
    from runtime.llm_client import LLMClient

    sims = {}
    llm = None
    if kind == "gpu" and spec.get("llm_ports"):
        llm = LLMClient(f"http://127.0.0.1:{spec['llm_ports'][dev_idx_pos(spec, dev_idx)]}/v1", spec["llm_model"])
    gov = GovernmentAgent(llm, tol_per_100k=spec["gov_tol"])
    reg = RegionalAgent(llm)

    def sim_of(fips):
        if fips not in sims:
            sims[fips] = CountySimulator(fips, base_seed=spec["seed"])
        return sims[fips]

    while True:
        msg = task_q.get()
        if msg is None:
            break
        tid, kind_t, p = msg["tid"], msg["kind"], msg["payload"]
        start = time.time()
        if kind == "gpu":
            torch.cuda.reset_peak_memory_stats()
        try:
            if kind_t == "PRELOAD":
                sim_of(p["fips"])
                out = {}
            elif kind_t == "WARMUP":
                out = CPUForwardSim.warmup(sim_of(p["fips"]), p["truth_params"], p["t_end"], p["ckpt_out"],
                                           n_worlds=p["n_worlds"])
            elif kind_t == "GOV_FORECAST":
                cs = sim_of(p["fips"])
                ckpt = CountySimulator.load_worlds(p["ckpt"])[0]          # forecasts start from world 0
                out = gov.forecast(cs, p["cases"], p["t"], p["epochs"], p["init_params"], ckpt,
                                   p["horizon"], p["iters"])
            elif kind_t == "BOOTSTRAP":
                from runtime.forecaster import Forecaster
                params, info = Forecaster(sim_of(p["fips"])).calibrate(p["cases"], p["t"], p["epochs"])
                out = {"params": params.tolist(), **info}
            elif kind_t == "GOV_DIRECTIVE":
                out = gov.directive(**p)
            elif kind_t == "REGIONAL":
                out = reg.interpret(**p)
            elif kind_t == "SIM":
                out = CPUForwardSim.step(sim_of(p["fips"]), p["truth_params"], p["ckpt_in"], p["t"],
                                         p["period"], p["school_closed"], p["work_closed"], p["ckpt_out"],
                                         n_worlds=p["n_worlds"])
            else:
                raise ValueError(kind_t)
            err = None
        except Exception:
            out, err = None, traceback.format_exc()
        end = time.time()
        peak = torch.cuda.max_memory_allocated() if kind == "gpu" else 0
        result_q.put({"tid": tid, "wid": wid, "start": start, "end": end, "out": out, "error": err,
                      "peak_gpu_bytes": int(peak)})


def dev_idx_pos(spec, dev_idx):
    return spec["gpus"].index(dev_idx)


class ResourcePool:
    """Spawns the workers; tracks free/busy; sends tasks; returns results."""

    def __init__(self, spec):
        ctx = mp.get_context("spawn")
        self.result_q = ctx.Queue()
        self.workers = {}          # wid -> dict(kind, q, proc)
        for i, g in enumerate(spec["gpus"]):
            self._spawn(ctx, f"gpu{i}", "gpu", g, spec)
        for i in range(spec["cpu_workers"]):
            self._spawn(ctx, f"cpu{i}", "cpu", i, spec)
        self.busy = set()

    def _spawn(self, ctx, wid, kind, dev, spec):
        q = ctx.Queue()
        p = ctx.Process(target=worker_main, args=(wid, kind, dev, spec, q, self.result_q), daemon=True)
        p.start()
        self.workers[wid] = {"kind": kind, "q": q, "proc": p}

    def free(self, kind):
        return [w for w, v in self.workers.items() if v["kind"] == kind and w not in self.busy]

    def of_kind(self, kind):
        return [w for w, v in self.workers.items() if v["kind"] == kind]

    def send(self, wid, tid, kind, payload):
        self.busy.add(wid)
        self.workers[wid]["q"].put({"tid": tid, "kind": kind, "payload": payload})

    def recv(self):
        r = self.result_q.get()
        self.busy.discard(r["wid"])
        if r["error"]:
            raise RuntimeError(f"task {r['tid']} on {r['wid']} failed:\n{r['error']}")
        return r

    def run_on_all(self, kind, make):
        """Setup helper: send make(wid) to every worker of `kind`, wait for all."""
        ws = self.of_kind(kind)
        for w in ws:
            tid, k, p = make(w)
            self.send(w, tid, k, p)
        return [self.recv() for _ in ws]

    def shutdown(self):
        for v in self.workers.values():
            v["q"].put(None)
        for v in self.workers.values():
            v["proc"].join(timeout=30)
