# Epidemic Differentiable ABM — three-county test package (`test-ABM` branch)

This is a minimal, self-contained copy of the COVID-19 agent-based model, from 2020-10-26 to 2021-04-25. It ships
one ready-to-run county, **01031 (Coffee, AL; 48,113 agents)**, with its population, case data, contact networks
and calibration. Any other county is built with `prepare_county.sh` (section 3). The examples below use 01031;
add `FIPS=<FIPS>` to any command for another county.

Stored results and calibrated parameters are also included for **13013 (Barrow, GA)** and **17037 (DeKalb, IL)**
in `reference_results/`. Their data and networks are not shipped; build them first with section 3.

`config.yaml` is set to run on the **CPU for 7 days** (`device: cpu`, `HORIZON_DAYS: 7`): one iteration of 01031 takes
about 3 minutes on 4 cores, so the default 30 iterations take about 1.5 hours (`CF_ITERS=5 bash run.sh` for fewer).
For the GPU set `device: cuda`; a GPU run with `HORIZON_DAYS: 182` reproduces the reference results for 01031 byte
for byte (`calibrated_params.txt` and `cf_raw_7.csv`).

## 1. Setup

```bash
git clone -b test-ABM https://github.com/complex-ai-lab/epi-diff-abm-dev.git
cd epi-diff-abm-dev
python3.11 -m venv .venv               # Python 3.11 (check `python --version`; clusters often default to another)
.venv/bin/pip install -r requirements.txt   # an NVIDIA GPU is strongly recommended for calibration
```

Both scripts use `python` by default. Either activate the venv (`source .venv/bin/activate`) or pass it
explicitly, e.g. `PY=.venv/bin/python bash calibrate.sh`.

Calibration uses `torch.compile`, which builds a small C helper against the Python headers. If it fails with
`fatal error: Python.h: No such file or directory` (no python3.11-devel on the node), point gcc at the cluster's
copy, e.g. `export CPATH=/sw/pkgs/arc/python/3.11.5/include/python3.11` (Great Lakes).

Preparing a new county (section 3) downloads from the Census API, which needs a free key
(https://api.census.gov/data/key_signup.html) in a `.env` file at the repo root:

```bash
echo "CENSUS_API_KEY=<your key>" > .env
```

## 2. The config file — `config.yaml` (repo root)

Everything is set in **`config.yaml`**. The block at the top is the one to edit:

```yaml
epidemic:
  EXPOSED_TO_INFECTED_TIME: 3        # E -> I, days
  INFECTED_TO_RECOVERED_TIME: 5      # I -> R, days

  HORIZON_DAYS: 7                    # run.sh: days simulated after the 14-day burn-in (1..182)
  R_T: null                          # transmission scale used by run.sh: null = calibrated weekly R_t,
                                     #   a number = that R_t every week, a list of 26 = one per week
  R_T_DAILY: null                    # daily R_t (replaces R_T): a list from 2020-10-26, or a CSV
  INITIAL_INFECTED: null             # fraction infected at day 0; null = calibrated
  K: null                            # reporting fraction (cases = k x new infections); null = calibrated

  R_T_MIN: 0.1                       # calibration: bounds and starting value of R_t
  R_T_MAX: 5.0
  R_T_INIT: 2.5
  R_T_BURN_IN: 1.0                   # fixed R_t during the 14 burn-in days

  IMMUNITY_WANING_MODE: fixed        # none | fixed | stochastic
  RECOVERED_TO_SUSCEPTIBLE_TIME: 60  # R -> S, days
  VACCINATED_TO_SUSCEPTIBLE_TIME: 90 # V -> S, days
```

`R_T` is the transmission scale called R_t in the paper. It is **not** the beta of an SIR/SEIR model, and not
the effective reproduction number of the simulated epidemic. Each day, a susceptible agent's infection
probability is `1 - exp(-λ)` with λ = R_t × susceptibility(age) / mean interactions(age) × the sum over its
infectious contacts of layer weight × infectiousness(E or I) × gamma infectiousness profile(days since
infection); see `_lam` in `covid_abm/substeps/new_transmission/transition.py`.

Below it are:
- **`run_settings`**: the calibration recipe (seed, contact-layer weights, Poisson loss, spline on log R_t,
  251 epochs) and which counterfactual types to run (`CF_TYPES`, `CF_ITERS`).
- **`simulation_metadata` / `state` / `substeps`**: the AgentTorch model definition, which you normally leave
  alone.

Any `run_settings` key can be overridden for one command from the shell, e.g. `EPOCHS=2 bash calibrate.sh`.
To use a different config file, run `CONFIG=my_config.yaml bash run.sh`.

## 3. Prepare a county's data and networks

01031 is ready to run. For any other county, build its inputs first. This takes about 10 minutes and needs
internet access and `CENSUS_API_KEY` (section 1):

```bash
bash prepare_county.sh 13013                    # everything below, in order
TARGET_N=76182 bash prepare_county.sh 13013     # fix the number of agents (default: the ACS county population)
STEPS="networks" bash prepare_county.sh 13013   # rerun only some steps
```

To match the stored `reference_results/`, use `TARGET_N=76182` for 13013 and `TARGET_N=93295` for 17037.

The steps, each a script you can also run by hand from the repo root:

| step | script | what it does | writes |
|---|---|---|---|
| `cases` | `scripts/delphi_api.py` | daily confirmed cases and deaths (Delphi Epidata, `indicator-combination`) | `data/delphi_county_data/<FIPS>_data.csv` |
| `census` | `scripts/census.py` | ACS 2020 age, household-size and occupation distributions | `data/state_data/<ST>/<FIPS>/agents_*.csv` |
| `industry` | `scripts/fetch_industry_c24030.py` | ACS C24030 employed persons by sector | `data/state_data/<ST>/<FIPS>/agents_occupations_c24030.csv` |
| `population` | `scripts/pums_population.py` | synthetic population: whole households from ACS PUMS, reweighted (IPU) to the county's age, household-size and sector totals | `data/population_data/<ST>_population_data/<FIPS>_population.csv`, `populations/pop<FIPS>/age.pickle`, `disease_stages.csv` |
| `county` | `scripts/process_counties.py` | observed cases for 2020-10-26 to 2021-04-11 (negatives smoothed); school / workplace closures (`data/county_policy_data/`, county level, else state level); CDC first doses | `data/processed_data/<FIPS>/202010-202104/daily_data.csv`, `populations/pop<FIPS>/intervention.csv`, `mapping.json` |
| `vacc65` | `scripts/backfill_vaccines_65plus.py` | CDC first doses for ages 65+ | `vaccines_65plus` column of `intervention.csv` |
| `burnin` | `scripts/add_burnin_days.py` | prepends the 14 burn-in days (2020-10-12 to 2020-10-25) | `intervention.csv` (196 rows), `burnin_days.txt` |
| `networks` | `networks/build_p0_networks.py` | 182 days of contact networks: household cliques, school and workplace small-world graphs, and a community layer scaled by Google mobility (`data/full_google_mob_data/`) | `data/networks/covid_output_p0/<FIPS>/mobility_networks/` |

The networks are written as `.pkl` files (about 1 GB per county; the shipped 01031 networks are compressed `.npz`
files, and both are read). The network step takes most of the time (about 8 minutes for 13013). Everything is
seeded, so a rerun gives the same county. Counties outside the states listed in `ST_MAP` in `prepare_county.sh`
need their state added there and to `FIPS_TO_ST` in the scripts.

Then calibrate (section 4) and run. Check: rebuilding 13013 with `TARGET_N=76182` reproduces the original case data
and intervention schedule exactly. The population matches to within one household. A 7-day run on it gives
simulated cases within about 10% of `reference_results/13013/`.

## 4. Calibrate the ABM

```bash
bash calibrate.sh                  # ~27 min on one A100 (set device: cuda first; impractically slow on CPU)
OVERWRITE=1 bash calibrate.sh      # redo an existing calibration
EPOCHS=2 bash calibrate.sh         # 1-minute smoke test
FIPS=13013 bash calibrate.sh       # another county
```

Calibration fits **26 weekly R_t values, the initial infected fraction and k** to the observed daily cases,
using the E→I, I→R, waning and vaccination settings in the config. It always uses the full window
(`HORIZON_DAYS` applies to `run.sh` only). The result is written to

```
result_graphs/01031/202010-202104/0.0005_<E->I>_<I->R>_True_True_False_metro_0/
    calibrated_params.txt   28 rows: R_t week 0..25, initial infected fraction, k
    r_daily.txt, spline_coef.txt, spline_meta.json, training_loss.csv, per-epoch plots
```

The folder name contains E→I and I→R, so calibrations with different durations are stored side by side, and
`run.sh` picks the one that matches the config. To use a specific calibration instead, pass
`CALIBRATION=path/to/calibrated_params.txt` to `run.sh`.

## 5. Generate counterfactuals

`run.sh` runs the calibrated model under one or more counterfactual (CF) scenarios, each `CF_ITERS` stochastic
iterations (default 30):

```bash
bash run.sh                                  # factual run (CF 7) -> results/01031/run/
CF_TYPES=1,2,3,4,7 RUN_NAME=cf bash run.sh   # all four counterfactuals + factual -> results/01031/cf/
CF_TYPES=1,7 CF_ITERS=5 RUN_NAME=quick bash run.sh
OVERWRITE=1 bash run.sh                      # replace an existing output folder
```

`CF_TYPES` can also be set in `config.yaml` (`run_settings.CF_TYPES`). Five types are available; any other
number is rejected:

| CF | scenario |
|---|---|
| 1 | all open (school open, work open) |
| 2 | school closed, work open |
| 3 | school open, work closed |
| 4 | all closed (school closed, work closed) |
| **7** | **factual** (observed school and work closures) |

CF 1–4 hold school and work open or closed for the whole run. All five use the observed vaccinations.

Output in `results/<FIPS>/<RUN_NAME>/` (default `RUN_NAME=run`):

| file | contents |
|---|---|
| `cf_raw_<type>.csv` | raw per-iteration output of each CF type |
| `counterfactual_data<type>*.csv`, `counterfactual_results<type>.png` | daily cases of each CF type, and a plot against the factual run |
| `cases_sim_vs_observed.csv` | `day, date, simulated_cases, simulated_cases_sd, observed_cases` (CF 7) |
| `seirv_daily.csv` | `day, date, S, E, I, R, V` — agent counts per day, mean over the iterations (CF 7) |
| `r_t_daily.csv` | `day, date, phase, r_t` — the R_t used on every simulated day (CF 7) |
| `config_used.yaml` | copy of the config the run used |

The three summary CSVs always come from CF 7, so include 7 in `CF_TYPES`. `day` is the simulation step:
days 0–13 (2020-10-12 to 2020-10-25) are an unscored burn-in, and day 14 is 2020-10-26, the first observed day.
`observed_cases` is blank after 2021-04-11, where the case data ends.

## 6. Run the ABM with a set rate

To run with your own R_t instead of the calibrated one, edit `config.yaml` and run `run.sh` (use `RUN_NAME`
so earlier results are not overwritten). Unset values (`null`) are taken from the calibration.

**Constant or weekly R_t** (keeps the calibrated initial infected fraction and k):

```yaml
  R_T: 1.2                                   # or a list of 26 weekly values
```
```bash
RUN_NAME=r_t_1.2 bash run.sh
```

**Daily R_t.** `R_T_DAILY` replaces `R_T` and takes one value per day.
- A list in the config starts on 2020-10-26 and needs at least `HORIZON_DAYS` values; the burn-in keeps
  `R_T_BURN_IN`:
  ```yaml
    R_T_DAILY: [1.30, 1.28, 1.25, 1.21, ...]
  ```
- A CSV with an `r_t` column is read the same way. If the CSV also has a `day` column, rows are placed by
  simulation day, burn-in included. The easiest way to make one is to edit the `r_t` column of a previous
  run's `r_t_daily.csv`:
  ```bash
  cp results/01031/run/r_t_daily.csv my_r_t.csv      # edit the r_t column
  ```
  ```yaml
    R_T_DAILY: my_r_t.csv                           # relative to the repo root
  ```
  ```bash
  RUN_NAME=my_r_t bash run.sh
  ```
  Feeding an unedited `r_t_daily.csv` back in reproduces that run exactly.

**Without any calibration.** Set `R_T` (or `R_T_DAILY`), `INITIAL_INFECTED` and `K`, then run
`RUN_NAME=my_params bash run.sh`. `reference_results/<FIPS>/config_<FIPS>.yaml` is a ready-made example: it
has the county's calibrated 26 weekly `R_T`, `INITIAL_INFECTED` and `K` filled in, so
`FIPS=<FIPS> CONFIG=reference_results/<FIPS>/config_<FIPS>.yaml bash run.sh` runs without a calibration file.

**Horizon.** `HORIZON_DAYS: 60` simulates 2020-10-26 to 2020-12-24 after the 14-day burn-in; the maximum is 182.
Because the randomness is fixed per day, a 60-day run is identical to the first 60 days of the full run.

Set rates combine with counterfactuals, e.g. `CF_TYPES=1,7 RUN_NAME=r_t_1.2_cf bash run.sh` with `R_T: 1.2`.
Check `results/01031/<RUN_NAME>/config_used.yaml` to confirm which settings a run used.

## 7. Where the data is

| path | contents |
|---|---|
| `populations/pop<FIPS>/age.pickle` | age group of each agent (0=20–29, 1=30–39, 2=40–49, 3=50–64, 4=65+, 5=<20) |
| `populations/pop<FIPS>/disease_stages.csv` | initial stage of each agent (all susceptible; seeding is by the initial infected fraction) |
| `populations/pop<FIPS>/intervention.csv` | one row per simulated day `t` (196 = 14 burn-in + 182): `date, school_intervention, occ_intervention` (0 open / 1 closed), `vaccines`, `vaccines_65plus` (first doses) |
| `data/processed_data/<FIPS>/202010-202104/daily_data.csv` | observed daily cases (Delphi COVIDcast); the fit uses `cases_singular` |
| `data/population_data/<STATE>_population_data/<FIPS>_population.csv` | synthetic population (age, household, occupation), input to the network build |
| `data/networks/covid_output_p0/<FIPS>/mobility_networks/` | contact networks: `HOUSEHOLD_NETWORK.npz`, `SCHOOL_NETWORK.npz`, `occnets/<t>.npz` and `randnets/<t>.npz` (workplace and community, one per observed day) |
| `data/full_google_mob_data/`, `data/county_policy_data/` | Google mobility reports (county rows only) and county closure policies, read by `prepare_county.sh` |
| `reference_results/<FIPS>/` | stored factual (CF 7) results of the paper model for 01031, 13013 and 17037, with the config (`config_<FIPS>.yaml`) that reproduces them |
| `result_graphs/`, `results/` | outputs written by the scripts |

## 8. Code map

| file | role |
|---|---|
| `main.py` | entry point; reads `config.yaml`, seeds, builds the simulator, calls `abm_nets.eval_net` |
| `abm_nets.py` | calibration loop (spline on log R_t, Poisson loss) and counterfactual / run loop |
| `covid_abm/substeps/new_transmission/transition.py` | disease dynamics: S→E→I→R, S→V vaccination, waning, interventions |
| `covid_abm/spline_basis.py` | B-spline basis for log R_t |
| `agent_torch/` | AgentTorch simulation framework |
| `calibrate.sh`, `run.sh` | the two launchers |
| `prepare_county.sh`, `scripts/`, `networks/` | data preparation and network generation for a new county (section 3) |

The model code comes from the `preetom-dev` branch of `epi-diff-abm-dev`.
