#!/usr/bin/env bash
source "$(dirname "$0")/pipeline.sh" || exit 1
stage manu
python run_suite.py --config config.yml
python make_paper_result_figures.py
publish experiment_runs/full_lnet=full_lnet experiment_workspace=experiment_workspace
