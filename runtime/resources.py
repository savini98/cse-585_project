"""Worker processes (one per GPU, several CPU workers) and the pool that tracks which are free.

Each worker is a persistent process: it builds a CountySimulator per county once (networks loaded
once) and then executes tasks from its queue. GPU worker i also talks to the vLLM server on GPU i.
"""
import multiprocessing as mp
import os
import queue
import sys
import threading
import time
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_llm_task(kind_t, p, agents_for):
    """Execute a GOV_DIRECTIVE or REGIONAL payload. `agents_for(server)` returns the (government,
    regional) agent pair bound to that LLM server (None = this worker's own server).

    Payload forms: the original keyword arguments (stateless prompts), or {"messages": [...]} built by
    runtime.context. An optional "llm_server" index routes the call to a given server (affinity); an
    optional "kv_hint" [conv, seq, next, keep] is sent as the request id (runtime/kv/hints.py)."""
    p = dict(p)
    srv = p.pop("llm_server", None)
    hint = p.pop("kv_hint", None)
    kw = {}
    if hint is not None:
        from .kv.hints import Hint
        kw["hint"] = Hint(*hint)
    gov, reg = agents_for(srv)
    if kind_t == "GOV_DIRECTIVE":
        out = gov.directive_messages(p["messages"], **kw) if "messages" in p else gov.directive(**p)
    elif kind_t == "REGIONAL":
        out = (reg.interpret_messages(p["messages"], p["previous"], **kw) if "messages" in p
               else reg.interpret(**p))
    else:
        raise ValueError(kind_t)
    if srv is not None:
        out["llm_server"] = srv
    return out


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
    llms = []
    own = None
    if kind == "gpu" and spec.get("llm_ports"):
        # a client for every server: by default the worker calls its own GPU's server; a payload with
        # "llm_server" (affinity) may name another one
        llms = [LLMClient(f"http://127.0.0.1:{port}/v1", spec["llm_model"]) for port in spec["llm_ports"]]
        own = dev_idx_pos(spec, dev_idx)
    agents = {}

    def agents_for(srv):
        i = own if srv is None else srv
        if i not in agents:
            llm = llms[i] if llms else None
            agents[i] = (GovernmentAgent(llm, tol_per_100k=spec["gov_tol"]), RegionalAgent(llm))
        return agents[i]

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
                out = GovernmentAgent.forecast(cs, p["cases"], p["t"], p["epochs"], p["init_params"], ckpt,
                                               p["horizon"], p["iters"])
            elif kind_t == "BOOTSTRAP":
                from runtime.forecaster import Forecaster
                params, info = Forecaster(sim_of(p["fips"])).calibrate(p["cases"], p["t"], p["epochs"])
                out = {"params": params.tolist(), **info}
            elif kind_t in ("GOV_DIRECTIVE", "REGIONAL"):
                out = run_llm_task(kind_t, p, agents_for)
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


def llm_thread_main(wid, idx, spec, task_q, result_q):
    """An LLM worker thread in the orchestrator process (--llm-concurrency N): LLM tasks no longer occupy
    a GPU worker; up to N run at once, spread over the servers (or routed by "llm_server")."""
    from .gov_agent import GovernmentAgent
    from .llm_client import LLMClient
    from .regional_agent import RegionalAgent
    llms = [LLMClient(f"http://127.0.0.1:{port}/v1", spec["llm_model"]) for port in spec["llm_ports"]]
    agents = {}

    def agents_for(srv):
        i = (idx % len(llms)) if srv is None else srv
        if i not in agents:
            agents[i] = (GovernmentAgent(llms[i], tol_per_100k=spec["gov_tol"]), RegionalAgent(llms[i]))
        return agents[i]
    while True:
        msg = task_q.get()
        if msg is None:
            break
        start = time.time()
        try:
            out, err = run_llm_task(msg["kind"], msg["payload"], agents_for), None
        except Exception:                      # noqa: BLE001
            out, err = None, traceback.format_exc()
        result_q.put({"tid": msg["tid"], "wid": wid, "start": start, "end": time.time(), "out": out, "error": err,
                      "peak_gpu_bytes": 0})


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
        for i in range(spec.get("llm_threads", 0)):
            q = queue.Queue()
            th = threading.Thread(target=llm_thread_main, args=(f"llm{i}", i, spec, q, self.result_q), daemon=True)
            th.start()
            self.workers[f"llm{i}"] = {"kind": "llm", "q": q, "proc": th}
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
