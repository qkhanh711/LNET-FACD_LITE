#!/usr/bin/env bash
source "$(dirname "$0")/pipeline.sh" || exit 1
stage 'first round'
exp=0_revision/experiments
validation=$exp/reviewer_validation
python -m unittest reviewer_revision.test_revision reviewer_single_service_v1.test_single
python -m reviewer_revision.run --output "$validation" --iterations 30
for module in additional_checks audit report; do
    python -m "reviewer_revision.$module" "$validation"
done
for module in preview_comment5 run_r1c1 convergence_r1c1 frontier_r1c1; do
    python -m "reviewer_revision.$module"
done
python -m reviewer_revision.main_euclidean_frontier --out "$exp/main_euclidean_frontier"
python -m reviewer_revision.audit_main_frontier
python -m reviewer_revision.report_main_frontier
for module in validate audit report; do
    python -m "reviewer_single_service_v1.$module"
done
python "$exp/dag_intervention_v1/run.py"
python "$exp/dag_intervention_v1/analyze.py"
python "$exp/legacy_r2c2_probe/run_probe.py"
python "$exp/legacy_r2c2_probe/summarize.py"
python "$exp/new_r2c2_main/run_new.py"
python "$exp/new_r2c2_main/summarize.py"
python "$exp/r2_controlled_comparison/run_comparison.py"
python "$exp/r2_controlled_comparison/summarize.py"
publish "$exp=" 0_revision/comment5_figures=comment5
