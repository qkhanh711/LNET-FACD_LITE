#!/usr/bin/env bash
source "$(dirname "$0")/pipeline.sh" || exit 1
stage 2ndround
g++ -O3 -shared -fPIC round2_fig3/refresh.cpp -o round2_fig3/refresh.so
exp=0_revision/experiments
ref="$results/first round/data"
# Only the reference comparison and iteration plots require Round 1 inputs.
if [[ -f "$ref/new_r2c2_main/all_runs.csv" ]]; then
    cp "$ref/new_r2c2_main/all_runs.csv" "$exp/new_r2c2_main/"
else
    python "$exp/new_r2c2_main/run_new.py"
    cp "$exp/new_r2c2_main/completed.csv" "$exp/new_r2c2_main/all_runs.csv"
fi
logs=single_service_v1
if [[ -f "$ref/$logs/COMPLETE.txt" ]] && [[ $(find "$ref/$logs" \( -name 'long_*_iterations.csv' -o -name 'init_*_iterations.csv' \) | wc -l) == 75 ]]; then
    mkdir -p "$exp/$logs"
    cp "$ref/$logs"/{init,long}_*_iterations.csv "$exp/$logs/"
else
    python -m reviewer_single_service_v1.validate
fi
python round2_fig3/run.py base 10
python round2_fig3/run.py corrected 9
python round2_fig3/report.py
(
    cd 0_revision_round2/experiments
    mkdir -p network plots
    for job in scale ai sensitivity network lfu bounded routed_size plot selection results; do
        python "$job.py"
    done
)
python 0_revision_round2/checks/check.py
mkdir -p 0_revision_round2/marginal/network
python 0_revision_round2/marginal/trial.py
python 0_revision_round2/marginal/analyze.py
publish round2_fig3=round2_fig3 0_revision_round2=
