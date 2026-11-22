"""GovernmentAgent: (1) forecast — GPU calibration + CF1-4 per county; (2) directive — an LLM turns
the county's forecast table (plus where the county stands among all regions) into a natural-language
directive for the regional agent. The directive is plain text; the regional agent has to interpret it."""
import re

from .forecaster import CF_NAMES, Forecaster

GOV_SYSTEM = (
    "You are the state government's epidemic response officer. Each week you issue one short directive "
    "to a county health department about school and workplace operations for the coming week. "
    "Policy rule: an option is acceptable if its forecast is within {tol} cases per 100k of the best option. "
    "Among acceptable options, choose the one with the fewest closures. "
    "Write the directive in plain English, 2-3 sentences, addressed to the county, stating clearly whether "
    "schools and workplaces must be open or closed. Do not use JSON, codes or option numbers. "
    "Start with 'DIRECTIVE:'."
)
N_CLOSED = {1: 0, 2: 1, 3: 1, 4: 2}


def forecast_table(cf, n_agents, tol):
    per = {k: 1e5 * cf[k]["total_mean"] / n_agents for k in cf}
    best = min(per.values())
    rows = []
    for k in sorted(cf):
        ok = per[k] - best <= tol
        rows.append(f"- {CF_NAMES[k]} ({N_CLOSED[k]} closures): {per[k]:.0f} cases per 100k, "
                    f"{per[k] - best:.0f} above the best -> {'acceptable' if ok else 'not acceptable'}")
    return "\n".join(rows)


def rule_choice(cf, n_agents, tol):
    """The CF the policy rule implies (fewest closures among acceptable, then fewest cases)."""
    per = {k: 1e5 * cf[k]["total_mean"] / n_agents for k in cf}
    best = min(per.values())
    ok = [k for k in cf if per[k] - best <= tol]
    return min(ok, key=lambda k: (N_CLOSED[k], per[k]))


class GovernmentAgent:
    def __init__(self, llm=None, tol_per_100k=50.0):
        self.llm = llm
        self.tol = tol_per_100k

    @staticmethod
    def forecast(cs, cases, t, epochs, init_params, ckpt, horizon, iters):
        fc = Forecaster(cs)
        params, cal = fc.calibrate(cases, t, epochs, init_params)
        cf, cfi = fc.counterfactuals(ckpt, t, params, horizon, iters)
        return {"params": params.tolist(), "cf": cf, **cal, **cfi}

    def directive(self, fips, name, n_agents, cf, horizon, rank, n_regions, date):
        user = (f"County: {name} (FIPS {fips}), population {n_agents:,}. Week starting {date}.\n"
                f"Forecast of reported cases over the next {horizon} days under each option:\n"
                f"{forecast_table(cf, n_agents, self.tol)}\n"
                f"Under all open, this county ranks {rank} of {n_regions} regions in forecast cases per 100k.\n"
                f"Issue the directive for the next 7 days.")
        out = self.llm.chat(GOV_SYSTEM.format(tol=self.tol), user, max_tokens=160)
        text = out["text"].strip()
        m = re.search(r"DIRECTIVE:\s*(.*)", text, re.S)
        out["directive"] = (m.group(1) if m else text).strip()
        out["prompt"] = user
        return out
