"""Forecaster (government agent's GPU work): warm-start calibration on cases up to day t, then
counterfactual forward runs CF1-4 from the county's checkpoint at t.

Parameterisation: 26 weekly R_t, initial infected fraction i0 and reporting fraction k, each a free
raw parameter squashed into its box (R in [R_T_MIN, R_T_MAX], i0 in [0, I0_MAX], k in [0, 1]).
Loss: Poisson NLL on daily reported cases over observation days [0, t - burn_in) plus an RW1
penalty on log R over the weeks the data reaches. Weeks after the last scored week are set to the
last scored week's R (flat extrapolation) when the parameters are used for forecasting.
"""
import os
import time

import numpy as np
import torch

from .sim_engine import NUM_WEEKS, CountySimulator

CF_NAMES = {1: "all open", 2: "school closed, work open", 3: "school open, work closed", 4: "all closed"}
CF_LEVERS = {1: (0, 0), 2: (1, 0), 3: (0, 1), 4: (1, 1)}   # (school_closed, work_closed)


def _logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class Forecaster:
    def __init__(self, cs: CountySimulator, lr=0.05, smooth_lambda=1.0):
        self.cs = cs
        self.lr = lr
        self.smooth_lambda = smooth_lambda
        self.r_min = float(os.environ.get("R_SPLINE_R_MIN", 0.1))
        self.r_max = float(os.environ.get("R_MAX", 5.0))
        self.i0_max = float(os.environ.get("I0_MAX", 0.01))

    # -- parameter box <-> raw ---------------------------------------------------------------
    def to_raw(self, params):
        p = np.asarray(params, dtype=float).ravel()
        r = (np.clip(p[:NUM_WEEKS], self.r_min, self.r_max) - self.r_min) / (self.r_max - self.r_min)
        return np.r_[_logit(r), _logit(p[-2] / self.i0_max), _logit(p[-1])]

    def from_raw(self, raw):
        R = self.r_min + (self.r_max - self.r_min) * torch.sigmoid(raw[:NUM_WEEKS])
        i0 = self.i0_max * torch.sigmoid(raw[NUM_WEEKS:NUM_WEEKS + 1])
        k = torch.sigmoid(raw[NUM_WEEKS + 1:])
        return torch.cat([R, i0, k])

    def default_params(self):
        init_r = float(os.environ.get("R_SPLINE_INIT_R", 1.0))
        return np.r_[np.full(NUM_WEEKS, min(init_r, 1.0)), 0.003, 0.25]

    # -- calibration -------------------------------------------------------------------------
    def calibrate(self, cases, t, epochs, init_params=None):
        """cases: reported daily cases for observation days 0..(t - burn_in - 1).
        Simulates days [0, t) each epoch. Returns (params[28] with flat extrapolation, info)."""
        cs = self.cs
        n_obs = t - cs.burn_in
        y = torch.tensor(np.asarray(cases[:n_obs], dtype=float), dtype=torch.float, device=cs.device)
        raw = torch.tensor(self.to_raw(init_params if init_params is not None else self.default_params()),
                           dtype=torch.float, device=cs.device, requires_grad=True)
        opt = torch.optim.Adam([raw], lr=self.lr)
        w_last = cs.week_of(t - 1)
        losses = []
        t0 = time.time()
        for ep in range(epochs):
            opt.zero_grad()
            params = self.from_raw(raw)[:, None]
            cs.set_params(params, counterfactual=True)  # True only skips a requires_grad assert
            st = cs.run(cs.restore_initial(), 0, t, cf_type=7, cf_iter=0, counterfactual=False)
            sim = cs.daily_cases(st)[cs.burn_in:t]
            lam = sim.clamp_min(1e-6)
            loss = (lam - y * torch.log(lam)).sum()
            if self.smooth_lambda > 0 and w_last >= 1:
                lr_ = torch.log(params[:w_last + 1, 0])
                loss = loss + self.smooth_lambda * ((lr_[1:] - lr_[:-1]) ** 2).sum()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        if cs.device.type == "cuda":
            torch.cuda.synchronize()
        with torch.no_grad():
            p = self.from_raw(raw).cpu().numpy().astype(float)
        p[w_last + 1:NUM_WEEKS] = p[w_last]
        return p, {"loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
                   "epochs": epochs, "calib_s": time.time() - t0}

    # -- counterfactual forecasts ------------------------------------------------------------
    @torch.no_grad()
    def counterfactuals(self, ckpt, t, params, horizon, iters, cf_types=(1, 2, 3, 4)):
        """Forward runs from a compact world checkpoint (world 0) at day t for `horizon` days. Returns
        {cf: {"daily_mean": [...], "total_mean": float}}."""
        cs = self.cs
        horizon = min(horizon, cs.num_steps - t)
        cs.set_params(params, counterfactual=True)
        out = {}
        t0 = time.time()
        for cf in cf_types:
            runs = []
            for it in range(iters):
                st = cs.run(cs.restore_compact(ckpt), t, horizon, cf_type=cf, cf_iter=it)
                runs.append(cs.daily_cases(st)[t:t + horizon].detach().cpu().numpy())
            m = np.mean(runs, axis=0)
            out[cf] = {"daily_mean": m.tolist(), "total_mean": float(m.sum())}
        if cs.device.type == "cuda":
            torch.cuda.synchronize()
        return out, {"cf_s": time.time() - t0, "horizon": horizon, "iters": iters}
