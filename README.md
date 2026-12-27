# FACD-Lite experiments

Use Bash on Linux with Python 3.13 and the Python venv module. Round 2 also needs g++ for the accelerated refresh solver. The tested environment uses Python 3.13.11. Keep the pinned SciPy version because the bounded solver calls its internal HiGHS interface.

## Setup

From the FACD_Code directory run

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r facd_sim/requirements.txt
cd facd_sim
python -m unittest reviewer_revision.test_revision reviewer_single_service_v1.test_single
```

If already inside facd_sim, start one level up with `cd ..`. No LaTeX installation or previous experiment outputs are required.

## Run

From facd_sim, choose one launcher or run all three in order.

```bash
./run_org.sh
./run1st.sh
./run2nd.sh
```

| Launcher | Output relative to FACD_Code | Scope |
|---|---|---|
| run_org.sh | `results/manu/` | Six simulation groups and combined manuscript plots using config.yml |
| run1st.sh | `results/first round/` | Fractional and single-service controllers, validation, reference bounds, Air Quality training, DAG and frontier comparisons |
| run2nd.sh | `results/2ndround/` | Corrected Fig. 3, network stress, Air and Bike training, model mismatch, initialization, runtime, paired intervals and exploratory MG comparisons |

Each output has a `data/` tree of numerical results and a `figs/` tree of plots. The original manuscript artwork and historical duplicate runs are outside the regeneration workflow. Historical submitted numbers can differ from the current simulation outputs. The exploratory comparison covers selected MG and MG+Q settings. It does not rerun every figure with MG.

Round 2 can start with an empty results directory. It reuses the first-round reference table and 75 iteration logs when available, otherwise it generates the missing prerequisites. Use a fresh output root after changing the code or configuration to avoid mixing old inputs and new results.

```bash
export FACD_RESULTS="$(mktemp -d)"
echo "$FACD_RESULTS"
./run2nd.sh
unset FACD_RESULTS
```

Keep the output root outside facd_sim. Full sweeps can take hours and use up to 13 worker processes. Each launcher builds in a temporary directory under the output root. On success it replaces matching output files and leaves other files intact. On failure it prints the retained working path for diagnosis. Rerunning starts a new working directory. Solver time limits, machine load and tie breaking can change results. Under severe constraints, feasible integer solutions may be suboptimal.

## Inputs and version control

Keep `facd_sim/reviewer_revision/data/AirQualityUCI.csv` from [UCI Air Quality](https://doi.org/10.24432/C59K5F) and `facd_sim/0_revision_round2/experiments/bike.zip` from [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset). These files are training inputs. The repository .gitignore excludes the entire generated results tree, virtual environments, caches and compiled libraries. Git still tracks files previously committed. Check `git ls-files results` before publishing an existing repository.
