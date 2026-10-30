#!/usr/bin/env python3
"""Regenerate one county's mobility networks for the P0 population.

Runs the unchanged generator (gen_mob_nw.generate_mobility_networks: per-day
occupation Watts-Strogatz rings, school ring, household cliques, and the
community layer via random_networks.py, which now tracks the Google mobility
LEVEL instead of compounding it) on the population csv currently in
data/population_data/<ST>_population_data/<FIPS>_population.csv, seeded, and
writes to <out_root>/<FIPS>/mobility_networks/ as pickles (182 days).

    python networks/build_p0_networks.py <FIPS> --out-root <dir> [--seed 20260915]
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                      # generator uses paths relative to networks/
sys.path.insert(0, HERE)
from gen_mob_nw import generate_mobility_networks  # noqa: E402

FIPS_TO_ST = {'01': 'AL', '13': 'GA', '17': 'IL', '19': 'IA', '20': 'KS', '21': 'KY', '22': 'LA',
              '26': 'MI', '27': 'MN', '29': 'MO', '30': 'MT', '36': 'NY', '38': 'ND', '39': 'OH',
              '40': 'OK', '42': 'PA', '46': 'SD', '47': 'TN', '48': 'TX', '51': 'VA'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fips")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--seed", type=int, default=20260915)
    ap.add_argument("--num-steps", type=int, default=182)
    ap.add_argument("--start-date", default="2020-10-12", help="Google mobility date of network day 0")
    a = ap.parse_args()
    st = FIPS_TO_ST[a.fips[:2]]
    random.seed(a.seed)
    np.random.seed(a.seed)
    pop_p = os.path.join(os.path.dirname(HERE), "data", "population_data",
                         f"{st}_population_data", f"{a.fips}_population.csv")
    pop = pd.read_csv(pop_p)
    if "GQ" not in pop.columns:
        sys.exit(f"{pop_p} is not a P0 population (no GQ column); refusing to build")
    ages = pop["Age"].astype(int).tolist()
    out_dir = os.path.join(a.out_root, a.fips)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    generate_mobility_networks(state_abbrev=st, county=a.fips, output_dir=out_dir,
                               num_steps=a.num_steps, ages_list=ages, to_pickle=True,
                               track_commutes=False, start_date_str=a.start_date)
    with open(os.path.join(out_dir, "P0_BUILD.txt"), "w") as f:
        f.write(f"population={pop_p}\nn_agents={len(pop)}\nseed={a.seed}\nnum_steps={a.num_steps}\nstart_date={a.start_date}\n"
                f"community_layer=level-tracking (random_networks.py P0 fix)\n"
                f"elapsed_s={time.time() - t0:.0f}\n")
    print(f"[build_p0_networks] {a.fips} done in {time.time() - t0:.0f}s -> {out_dir}")


if __name__ == "__main__":
    main()
