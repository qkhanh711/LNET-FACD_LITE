from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .config import deep_update
from .metrics import aggregate_mean_ci, best_at_target, nondominated, score_outputs
from .policies import iter_policy_grid, lfu_periodic, lfu_ttl, facd_lite
from .workload import Workload, generate_workload


def _write_json(path: Path, data: Dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_transform_validation(cfg: Dict, dirs: Dict[str, Path]) -> Dict:
    start = time.time()
    fig_cfg = cfg["experiments"]["figure1"]
    rng = np.random.default_rng(cfg["run"]["random_seed_base"] + 1)
    rows = []
    for mu in fig_cfg["mu_values"]:
        for kappa in fig_cfg["kappa_values"]:
            gamma = float(mu) * (1.0 - math.exp(-float(kappa)))
            for ratio in fig_cfg["u_over_mu_values"]:
                u = float(ratio) * float(mu)
                n = int(fig_cfg["query_epochs_per_point"])
                chunk = int(fig_cfg["chunk_size"])
                total = 0.0
                done = 0
                while done < n:
                    take = min(chunk, n - done)
                    ages = rng.exponential(scale=1.0 / u, size=take)
                    lags = rng.poisson(float(mu) * ages)
                    total += float(np.sum(1.0 - np.exp(-float(kappa) * lags)))
                    done += take
                empirical = total / n
                theory = gamma / (u + gamma) if gamma > 0 else 0.0
                rows.append(
                    {
                        "mu": float(mu),
                        "kappa": float(kappa),
                        "u_over_mu": float(ratio),
                        "u": u,
                        "empirical": empirical,
                        "theory": theory,
                        "abs_error": abs(empirical - theory),
                        "rel_error": abs(empirical - theory) / max(theory, 1e-12),
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(dirs["raw"] / "figure1_transform.csv", index=False)

    gamma = 1.0
    U = 50.0
    theta = 1.0
    ratios = np.logspace(-3, 3, 241)
    grid = np.linspace(0.0, U, int(fig_cfg["waterfill_grid_points"]))
    wf_rows = []
    max_gap = 0.0
    for ratio in ratios:
        W = float(ratio) * theta
        closed = min(U, max(0.0, math.sqrt(W * gamma / theta) - gamma))
        values = W * gamma / (grid + gamma) + theta * grid
        idx = int(np.argmin(values))
        brute = float(grid[idx])
        gap = float(W * gamma / (closed + gamma) + theta * closed - values[idx])
        max_gap = max(max_gap, abs(gap))
        wf_rows.append({"W_over_theta": float(ratio), "closed": closed, "brute": brute, "objective_gap": gap})
    wf = pd.DataFrame(wf_rows)
    wf.to_csv(dirs["raw"] / "figure1_waterfill.csv", index=False)
    return {
        "experiment_id": "figure1_transform_waterfill",
        "status": "success",
        "run_dir": str(dirs["root"]),
        "wall_time_seconds": time.time() - start,
        "primary_metric": {"name": "max_transform_relative_error", "value": float(df["rel_error"].max())},
        "max_waterfill_objective_gap": max_gap,
    }


def _score_seed_job(args: Tuple[Dict, List[str], int, Optional[int], Optional[float], str]) -> List[Dict]:
    cfg, methods, seed, n_agents, alpha, experiment_id = args
    w = generate_workload(cfg, int(seed), n_agents=n_agents, alpha=alpha)
    outputs = iter_policy_grid(w, cfg, methods, int(seed))
    scored = score_outputs(w, outputs)
    scored["experiment_id"] = experiment_id
    return scored.to_dict(orient="records")


def run_policy_grid(
    cfg: Dict,
    dirs: Dict[str, Path],
    experiment_id: str,
    methods: Iterable[str],
    seeds: Iterable[int],
    n_agents: Optional[int] = None,
    alpha: Optional[float] = None,
) -> pd.DataFrame:
    methods = list(methods)
    seeds = [int(s) for s in seeds]
    workers = int(cfg["run"].get("parallel_workers", 1))
    jobs = [(cfg, methods, seed, n_agents, alpha, experiment_id) for seed in seeds]
    if workers > 1 and len(jobs) > 1:
        start_method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        with mp.get_context(start_method).Pool(processes=min(workers, len(jobs))) as pool:
            records_nested = list(
                tqdm(
                    pool.imap(_score_seed_job, jobs),
                    total=len(jobs),
                    desc=f"{experiment_id} seeds",
                    leave=False,
                )
            )
        records = [row for block in records_nested for row in block]
        df = pd.DataFrame(records)
    else:
        rows: List[pd.DataFrame] = []
        for seed in tqdm(seeds, desc=f"{experiment_id} seeds", leave=False):
            records = _score_seed_job((cfg, methods, seed, n_agents, alpha, experiment_id))
            rows.append(pd.DataFrame(records))
        df = pd.concat(rows, ignore_index=True)
    suffix = experiment_id
    if n_agents is not None:
        suffix += f"_N{int(n_agents)}"
    if alpha is not None:
        suffix += f"_alpha{float(alpha):.2f}".replace(".", "p")
    df.to_csv(dirs["raw"] / f"{suffix}_raw.csv", index=False)
    return df


def aggregate_frontier(raw: pd.DataFrame, dirs: Dict[str, Path], name: str) -> Dict[str, pd.DataFrame]:
    metrics = [
        "error",
        "bytes_norm",
        "store_norm",
        "objective",
        "capacity_violation",
        "store_over_rate",
        "refresh_rate",
        "direct_query_rate",
        "relay_query_rate",
    ]
    agg = aggregate_mean_ci(raw, ["method", "knob", "beta"], metrics)
    nd = nondominated(
        agg.rename(columns={"bytes_norm_mean": "bytes_norm", "error_mean": "error"}),
        x="bytes_norm",
        y="error",
    )
    nd = nd.rename(columns={"bytes_norm": "bytes_norm_mean", "error": "error_mean"})
    agg.to_csv(dirs["tables"] / f"{name}_aggregate.csv", index=False)
    nd.to_csv(dirs["tables"] / f"{name}_nondominated.csv", index=False)
    target = best_at_target(agg, float(raw.attrs.get("target_error", 0.05)))
    target.to_csv(dirs["tables"] / f"{name}_target.csv", index=False)
    return {"aggregate": agg, "nondominated": nd, "target": target}


def run_frontier(cfg: Dict, dirs: Dict[str, Path]) -> Dict:
    start = time.time()
    methods = cfg["experiments"]["figure2"]["methods"]
    seeds = cfg["experiments"]["seeds"]
    raw = run_policy_grid(cfg, dirs, "figure2_frontier", methods, seeds)
    raw.attrs["target_error"] = float(cfg["solver"]["target_error"])
    tables = aggregate_frontier(raw, dirs, "figure2_frontier")
    facd = tables["target"][tables["target"]["method"] == "facd_lite"]
    primary = None
    if not facd.empty:
        primary = {
            "name": "facd_lite_target_bytes_norm",
            "value": float(facd.iloc[0]["bytes_norm_mean"]),
        }
    return {
        "experiment_id": "figure2_frontier",
        "status": "success",
        "run_dir": str(dirs["root"]),
        "wall_time_seconds": time.time() - start,
        "primary_metric": primary,
    }


def run_ablation(cfg: Dict, dirs: Dict[str, Path]) -> Dict:
    start = time.time()
    methods = cfg["experiments"]["figure3"]["methods"]
    seeds = cfg["experiments"]["seeds"]
    raw = run_policy_grid(cfg, dirs, "figure3_ablation", methods, seeds)
    raw.attrs["target_error"] = float(cfg["solver"]["target_error"])
    tables = aggregate_frontier(raw, dirs, "figure3_ablation")
    return {
        "experiment_id": "figure3_ablation",
        "status": "success",
        "run_dir": str(dirs["root"]),
        "wall_time_seconds": time.time() - start,
        "primary_metric": {"name": "methods_evaluated", "value": int(raw["method"].nunique())},
    }


def run_dag_sensitivity(cfg: Dict, dirs: Dict[str, Path]) -> Dict:
    start = time.time()
    fig_cfg = cfg["experiments"].get("figure3b", {})
    if not fig_cfg.get("enabled", False):
        return {
            "experiment_id": "figure3b_dag_sensitivity",
            "status": "skipped",
            "run_dir": str(dirs["root"]),
            "wall_time_seconds": 0.0,
            "primary_metric": None,
        }

    methods = fig_cfg.get("methods", ["facd_lite", "facd_no_dag"])
    seeds = fig_cfg.get("seeds", cfg["experiments"]["seeds"])
    correlations = [float(x) for x in fig_cfg.get("workflow_object_correlation", [0.0])]
    target_error = float(cfg["solver"]["target_error"])
    all_targets = []
    diag_rows = []
    for corr in correlations:
        workload_overrides = dict(fig_cfg.get("workload_overrides", {}))
        workload_overrides["workflow_object_correlation"] = corr
        stress_cfg = deep_update(cfg, {"workload": workload_overrides})
        name = f"figure3b_dag_sensitivity_corr{corr:.2f}".replace(".", "p")
        raw = run_policy_grid(stress_cfg, dirs, name, methods, seeds)
        raw.attrs["target_error"] = target_error
        tables = aggregate_frontier(raw, dirs, name)
        target = tables["target"].copy()
        target["workflow_object_correlation"] = corr
        all_targets.append(target)

        seed_diag = raw.drop_duplicates("seed")
        diag_rows.append(
            {
                "workflow_object_correlation": corr,
                "workflow_weight_cv_mean": float(seed_diag["workflow_weight_cv"].mean()),
                "workflow_weight_p95_p50_mean": float(seed_diag["workflow_weight_p95_p50"].mean()),
                "weighted_unweighted_demand_corr_mean": float(seed_diag["weighted_unweighted_demand_corr"].mean()),
                "n_seeds": int(seed_diag["seed"].nunique()),
            }
        )

    target_df = pd.concat(all_targets, ignore_index=True)
    target_df.to_csv(dirs["tables"] / "figure3b_dag_sensitivity_target.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(dirs["tables"] / "figure3b_dag_sensitivity_workload.csv", index=False)

    primary = {"name": "facd_minus_nodag_gap_at_max_corr", "value": None}
    max_corr = max(correlations)
    high = target_df[target_df["workflow_object_correlation"] == max_corr]
    facd = high[high["method"] == "facd_lite"]
    nodag = high[high["method"] == "facd_no_dag"]
    if not facd.empty and not nodag.empty:
        gap = float(nodag.iloc[0]["bytes_norm_mean"] - facd.iloc[0]["bytes_norm_mean"])
        primary = {"name": "nodag_minus_facd_bytes_norm_at_max_corr", "value": gap}
    return {
        "experiment_id": "figure3b_dag_sensitivity",
        "status": "success",
        "run_dir": str(dirs["root"]),
        "wall_time_seconds": time.time() - start,
        "primary_metric": primary,
    }


def run_scaling(cfg: Dict, dirs: Dict[str, Path]) -> Dict:
    start = time.time()
    methods = cfg["experiments"]["figure4"]["methods"]
    seeds = cfg["experiments"]["seeds"]
    all_targets = []
    all_raw_paths = []
    for alpha in cfg["experiments"]["figure4"]["popularity_alpha"]:
        for n_agents in cfg["experiments"]["figure4"]["agents"]:
            raw = run_policy_grid(
                cfg,
                dirs,
                "figure4_scaling",
                methods,
                seeds,
                n_agents=int(n_agents),
                alpha=float(alpha),
            )
            raw.attrs["target_error"] = float(cfg["solver"]["target_error"])
            name = f"figure4_scaling_N{int(n_agents)}_alpha{float(alpha):.2f}".replace(".", "p")
            tables = aggregate_frontier(raw, dirs, name)
            target = tables["target"].copy()
            target["n_agents"] = int(n_agents)
            target["popularity_alpha"] = float(alpha)
            all_targets.append(target)
            all_raw_paths.append(str(dirs["raw"] / f"{name}_raw.csv"))
    target_df = pd.concat(all_targets, ignore_index=True)
    target_df.to_csv(dirs["tables"] / "figure4_scaling_target.csv", index=False)
    return {
        "experiment_id": "figure4_scaling",
        "status": "success",
        "run_dir": str(dirs["root"]),
        "wall_time_seconds": time.time() - start,
        "primary_metric": {"name": "scale_points", "value": int(len(target_df))},
        "raw_files": all_raw_paths,
    }


def run_burst_stress(cfg: Dict, dirs: Dict[str, Path]) -> Dict:
    start = time.time()
    bcfg = cfg["experiments"]["figure5"]
    if not bcfg.get("enabled", False):
        return {
            "experiment_id": "figure5_burst",
            "status": "skipped",
            "run_dir": str(dirs["root"]),
            "wall_time_seconds": 0.0,
            "primary_metric": None,
        }
    seed = int(cfg["experiments"]["seeds"][0])
    base = generate_workload(cfg, seed)
    rows = []
    beta = 1.0
    for rho in bcfg["burst_multipliers"]:
        for delay in bcfg["price_delays"]:
            for damping in bcfg["damping_values"]:
                rng = np.random.default_rng(seed + int(rho * 1000) + int(delay * 17) + int(damping * 100))
                burst_objects = rng.choice(
                    base.n_objects,
                    size=max(1, int(float(bcfg["burst_fraction"]) * base.n_objects)),
                    replace=False,
                )
                prev_obj = None
                for round_idx in range(int(bcfg["rounds"])):
                    w = generate_workload(cfg, seed + round_idx)
                    in_burst = (round_idx % int(bcfg["burst_every_rounds"])) < int(bcfg["burst_duration_rounds"])
                    if in_burst:
                        w.mu[burst_objects] *= float(rho)
                        w.gamma = w.mu[None, :] * (1.0 - np.exp(-w.kappa))
                    effective_beta = beta * (1.0 + 0.03 * float(delay)) / max(float(damping), 1e-9)
                    facd = facd_lite(w, effective_beta)
                    ttl = lfu_ttl(w, 1.0)
                    periodic = lfu_periodic(w, 1.0)
                    from .metrics import score_policy

                    for out in [facd, ttl, periodic]:
                        m = score_policy(w, out, evaluation_beta=beta)
                        m.update(
                            {
                                "round": round_idx,
                                "burst_multiplier": float(rho),
                                "price_delay": int(delay),
                                "damping": float(damping),
                                "in_burst": bool(in_burst),
                            }
                        )
                        rows.append(m)
                    prev_obj = None
    df = pd.DataFrame(rows)
    df.to_csv(dirs["raw"] / "figure5_burst_raw.csv", index=False)
    agg = aggregate_mean_ci(df, ["method", "round", "burst_multiplier", "price_delay", "damping"], ["objective", "capacity_violation", "error", "bytes_norm"])
    agg.to_csv(dirs["tables"] / "figure5_burst_aggregate.csv", index=False)
    return {
        "experiment_id": "figure5_burst",
        "status": "success",
        "run_dir": str(dirs["root"]),
        "wall_time_seconds": time.time() - start,
        "primary_metric": {"name": "time_series_rows", "value": int(len(df))},
    }


def write_experiment_workspace_specs(cfg: Dict) -> None:
    workspace = Path("experiment_workspace")
    workspace.mkdir(parents=True, exist_ok=True)
    baselines = {
        "empirical_questions": [
            {
                "question_id": "Q_exp1",
                "goal_id": "G_exp_transform",
                "question": "Does the Poisson-refresh version-risk transform match simulated query-observed lags?",
                "recommended_datasets": ["trace-shaped synthetic FACD simulator"],
                "required_metrics": ["relative_transform_error", "waterfill_objective_gap"],
                "must_test_baselines": ["closed-form transform", "brute-force waterfill grid"],
                "optional_baselines": [],
                "reproducibility_notes": ["Use fixed RNG seed and configured query_epochs_per_point."],
            },
            {
                "question_id": "Q_exp2",
                "goal_id": "G_exp_frontier",
                "question": "Does FACD-Lite improve the byte-error Pareto frontier versus all appendix baselines?",
                "recommended_datasets": ["trace-shaped synthetic FACD simulator"],
                "required_metrics": ["error", "bytes_norm", "store_norm", "objective"],
                "must_test_baselines": cfg["experiments"]["figure2"]["methods"],
                "optional_baselines": [],
                "reproducibility_notes": ["Report mean and 95% CI over configured seeds."],
            },
            {
                "question_id": "Q_exp3",
                "goal_id": "G_exp_ablation",
                "question": "Which FACD components explain byte savings at matched error?",
                "recommended_datasets": ["trace-shaped synthetic FACD simulator"],
                "required_metrics": ["target_bytes_norm", "objective"],
                "must_test_baselines": cfg["experiments"]["figure3"]["methods"],
                "optional_baselines": [],
                "reproducibility_notes": ["Select least-byte point satisfying target error."],
            },
            {
                "question_id": "Q_exp3b",
                "goal_id": "G_exp_dag_sensitivity",
                "question": "When does workflow-DAG weighting materially improve the target-error operating point?",
                "recommended_datasets": ["trace-shaped synthetic FACD simulator with DAG-critical specialization sweep"],
                "required_metrics": ["target_bytes_norm", "workflow_weight_cv", "weighted_unweighted_demand_corr"],
                "must_test_baselines": cfg["experiments"].get("figure3b", {}).get("methods", ["facd_lite", "facd_no_dag"]),
                "optional_baselines": [],
                "reproducibility_notes": ["Sweep workflow-object correlation from config and report all points."],
            },
            {
                "question_id": "Q_exp4",
                "goal_id": "G_exp_scaling",
                "question": "How does byte cost scale with mesh size and context overlap?",
                "recommended_datasets": ["trace-shaped synthetic FACD simulator"],
                "required_metrics": ["bytes_norm", "bytes_per_agent", "target_status"],
                "must_test_baselines": cfg["experiments"]["figure4"]["methods"],
                "optional_baselines": [],
                "reproducibility_notes": ["Sweep N and Zipf alpha from config."],
            },
        ]
    }
    _write_json(workspace / "experiment_baselines.json", baselines)

    design = {
        "experiments": [
            {
                "experiment_id": "figure1_transform_waterfill",
                "title": "Version-risk transform and water-filling validation",
                "goal_id": "G_exp_transform",
                "addresses_questions": ["Q_exp1"],
                "dataset": "synthetic one-store one-relay Poisson process",
                "baselines": ["closed-form transform", "brute-force grid"],
                "metrics": ["max_relative_error", "max_objective_gap"],
                "ablations": ["mu", "u_over_mu", "kappa"],
                "success_criteria": "relative transform error small and waterfill objective gap near grid resolution",
                "end_stage": 4,
            },
            {
                "experiment_id": "figure2_frontier",
                "title": "Byte-error Pareto frontier",
                "goal_id": "G_exp_frontier",
                "addresses_questions": ["Q_exp2"],
                "dataset": "trace-shaped synthetic FACD workloads",
                "baselines": cfg["experiments"]["figure2"]["methods"],
                "metrics": ["error", "bytes_norm", "store_norm", "objective"],
                "ablations": ["beta_grid", "baseline_tuning_grid", "seed"],
                "success_criteria": "FACD-Lite is nondominated and competitive at target error",
                "end_stage": 4,
            },
            {
                "experiment_id": "figure3_ablation",
                "title": "FACD component ablation",
                "goal_id": "G_exp_ablation",
                "addresses_questions": ["Q_exp3"],
                "dataset": "trace-shaped synthetic FACD workloads",
                "baselines": cfg["experiments"]["figure3"]["methods"],
                "metrics": ["target_bytes_norm", "objective"],
                "ablations": ["workflow weights", "waterfilling", "menu"],
                "success_criteria": "Full FACD-Lite has lower bytes than major ablations at target error",
                "end_stage": 4,
            },
            {
                "experiment_id": "figure3b_dag_sensitivity",
                "title": "DAG sensitivity ablation",
                "goal_id": "G_exp_dag_sensitivity",
                "addresses_questions": ["Q_exp3b"],
                "dataset": "trace-shaped synthetic FACD workloads with critical-object specialization",
                "baselines": cfg["experiments"].get("figure3b", {}).get("methods", ["facd_lite", "facd_no_dag"]),
                "metrics": ["target_bytes_norm", "weighted_unweighted_demand_corr"],
                "ablations": ["workflow_object_correlation", "workflow_weight_dispersion"],
                "success_criteria": "Report the FACD-Lite versus FACD-NoDAG target-byte gap as workflow criticality decouples from raw demand",
                "end_stage": 4,
            },
            {
                "experiment_id": "figure4_scaling",
                "title": "Scaling with mesh size and context overlap",
                "goal_id": "G_exp_scaling",
                "addresses_questions": ["Q_exp4"],
                "dataset": "trace-shaped synthetic FACD workloads",
                "baselines": cfg["experiments"]["figure4"]["methods"],
                "metrics": ["bytes_norm", "bytes_per_agent"],
                "ablations": ["N", "Zipf alpha", "seed"],
                "success_criteria": "FACD-Lite remains competitive as N increases",
                "end_stage": 4,
            },
        ],
        "batching_rationale": "All experiments share the same vectorized FACD workload generator and scoring pipeline.",
    }
    _write_json(workspace / "experiment_design.json", design)
    (workspace / "experiment_rationale.md").write_text(
        "## Experiment Rationale\n\n"
        "The suite implements the protocol in `paper_workspace/final_paper.md`: every policy emits "
        "`(m,u,p^0,p^r)` implicitly via assignments and refresh rates, and every policy is scored "
        "by the same workflow-weighted error, hop-byte cost, store load, and target-error selection. "
        "Poisson-refresh policies use the exact geometric transform; periodic and TTL policies use "
        "their renewal/query-epoch transforms rather than the Poisson formula.\n",
        encoding="utf-8",
    )
    (workspace / "experiment_literature.md").write_text(
        "## Baseline Survey\n\n"
        "Baselines are taken directly from the Appendix of `paper_workspace/final_paper.md`: "
        "Always-Fresh, Round-Broadcast, LFU-TTL, LFU-Periodic, Version-Age-Only WF, PopMenu-WF, "
        "RandomMenu-WF, FACD-NoDAG, FACD-NoWF, NoRelay, and GreedyMenu-StaticU.\n",
        encoding="utf-8",
    )
    (workspace / "literature_handoff.md").write_text(
        "## Literature Handoff Summary\n\n"
        "No external dataset exposes all required FACD fields; the paper therefore uses a trace-shaped "
        "synthetic simulator. Baseline definitions and tuning grids are grounded in the final-paper "
        "Appendix and `config.yml`.\n",
        encoding="utf-8",
    )


def run_all_experiments(cfg: Dict, dirs: Dict[str, Path], experiments: Optional[List[str]] = None) -> List[Dict]:
    write_experiment_workspace_specs(cfg)
    requested = experiments or ["figure1", "figure2", "figure3", "figure3b", "figure4", "figure5"]
    logs: List[Dict] = []
    steps = []
    if "figure1" in requested:
        steps.append(("figure1", run_transform_validation))
    if "figure2" in requested:
        steps.append(("figure2", run_frontier))
    if "figure3" in requested:
        steps.append(("figure3", run_ablation))
    if "figure3b" in requested:
        steps.append(("figure3b", run_dag_sensitivity))
    if "figure4" in requested:
        steps.append(("figure4", run_scaling))
    if "figure5" in requested:
        steps.append(("figure5", run_burst_stress))

    for _, runner in tqdm(steps, desc="FACD experiments", leave=False):
        logs.append(runner(cfg, dirs))
    return logs
