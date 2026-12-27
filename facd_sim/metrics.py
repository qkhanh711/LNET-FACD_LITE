from __future__ import annotations

from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

from .policies import FRESH, INACTIVE, PolicyOutput, periodic_risk, poisson_risk, ttl_risk
from .workload import Workload


def _risk_for_policy(w: Workload, out: PolicyOutput, r: int) -> np.ndarray:
    if out.refresh_model == "periodic":
        return periodic_risk(w.gamma, out.refresh[r][None, :])
    if out.refresh_model == "ttl":
        ttl = out.metadata["ttl"][r][None, :]
        demand_ro = out.metadata["demand_ro"][r][None, :]
        return ttl_risk(w.gamma, demand_ro, ttl)
    if out.refresh_model == "fresh":
        return np.zeros_like(w.q)
    return poisson_risk(w.gamma, out.refresh[r][None, :])


def score_policy(w: Workload, out: PolicyOutput, evaluation_beta: float | None = None) -> Dict:
    assignment = out.assignment
    direct = assignment == FRESH
    active_relay = assignment >= 0

    direct_rate_by_object = np.where(direct, w.q, 0.0).sum(axis=0)
    relay_rate_by_object = np.where(active_relay, w.q, 0.0).sum(axis=0)
    refresh_by_object = out.refresh.sum(axis=0)

    fresh_hop_bytes = float(np.sum(np.where(direct, w.q, 0.0) * w.sizes[None, :] * w.fresh_hops))
    relay_hop_bytes = 0.0
    error_num = 0.0
    for r in range(w.n_relays):
        mask = assignment == r
        if not mask.any():
            continue
        rates = np.where(mask, w.q, 0.0)
        relay_hop_bytes += float(np.sum(rates * w.sizes[None, :] * w.relay_hops[:, r][:, None]))
        risk = _risk_for_policy(w, out, r)
        error_num += float(np.sum(rates * w.psi_true * risk))
    refresh_hop_bytes = float(np.sum(out.refresh * w.sizes[None, :] * w.refresh_hops))

    total_hop_bytes = fresh_hop_bytes + relay_hop_bytes + refresh_hop_bytes
    store_bytes = float(np.sum(w.sizes * (direct_rate_by_object + refresh_by_object)))
    store_request_rate = float(np.sum(direct_rate_by_object + refresh_by_object))
    total_query_rate = float(np.sum(w.q))
    relay_query_rate = float(np.sum(relay_rate_by_object))
    direct_query_rate = float(np.sum(direct_rate_by_object))

    error = error_num / w.error_denominator if w.error_denominator > 0 else 0.0
    bytes_norm = total_hop_bytes / w.always_fresh_hop_bytes
    store_norm = store_bytes / w.always_fresh_store_bytes
    beta = float(out.beta if evaluation_beta is None else evaluation_beta)
    objective = error + beta * bytes_norm
    capacity = float(w.cfg["workload"]["link_capacity_factor"]) * w.always_fresh_hop_bytes
    violation = max(0.0, total_hop_bytes - capacity) / w.always_fresh_hop_bytes

    store_over = np.maximum(direct_rate_by_object + refresh_by_object - w.store_budget, 0.0)
    weighted_object_demand = np.sum(w.psi_true * w.q, axis=0)
    unweighted_object_demand = np.sum(w.q, axis=0)
    if np.std(weighted_object_demand) > 1e-12 and np.std(unweighted_object_demand) > 1e-12:
        demand_corr = float(np.corrcoef(weighted_object_demand, unweighted_object_demand)[0, 1])
    else:
        demand_corr = 1.0
    workflow_mean = max(float(np.mean(w.workflow_weight)), 1e-12)
    drop = 0.0
    return {
        "method": out.method,
        "knob": out.knob,
        "seed": w.seed,
        "n_agents": w.n_agents,
        "n_objects": w.n_objects,
        "popularity_alpha": w.object_popularity_alpha,
        "beta": out.beta,
        "error": error,
        "bytes_norm": bytes_norm,
        "store_norm": store_norm,
        "objective": objective,
        "drop": drop,
        "capacity_violation": violation,
        "store_over_rate": float(store_over.sum()),
        "fresh_hop_bytes": fresh_hop_bytes,
        "relay_hop_bytes": relay_hop_bytes,
        "refresh_hop_bytes": refresh_hop_bytes,
        "total_hop_bytes": total_hop_bytes,
        "store_bytes": store_bytes,
        "store_request_rate": store_request_rate,
        "total_query_rate": total_query_rate,
        "direct_query_rate": direct_query_rate,
        "relay_query_rate": relay_query_rate,
        "refresh_rate": float(out.refresh.sum()),
        "menu_items": int(out.menu.sum()),
        "active_pairs": w.active_pairs,
        "scoring_horizon": w.scoring_horizon,
        "refresh_model": out.refresh_model,
        "workflow_weight_cv": float(np.std(w.workflow_weight) / workflow_mean),
        "workflow_weight_p95_p50": float(np.percentile(w.workflow_weight, 95) / max(np.percentile(w.workflow_weight, 50), 1e-12)),
        "weighted_unweighted_demand_corr": demand_corr,
    }


def score_outputs(w: Workload, outputs: Iterable[PolicyOutput]) -> pd.DataFrame:
    return pd.DataFrame([score_policy(w, out) for out in outputs])


def nondominated(df: pd.DataFrame, x: str = "bytes_norm", y: str = "error") -> pd.DataFrame:
    rows: List[pd.Series] = []
    for _, group in df.sort_values([x, y]).groupby("method", sort=False):
        best_y = float("inf")
        keep = []
        for idx, row in group.sort_values([x, y]).iterrows():
            if row[y] < best_y - 1e-12:
                keep.append(idx)
                best_y = float(row[y])
        rows.append(group.loc[keep])
    if not rows:
        return df.iloc[0:0].copy()
    return pd.concat(rows, ignore_index=True)


def aggregate_mean_ci(df: pd.DataFrame, group_cols: List[str], metrics: List[str]) -> pd.DataFrame:
    grouped = df.groupby(group_cols, dropna=False)
    parts = []
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        row["n"] = int(group["seed"].nunique()) if "seed" in group else int(len(group))
        for metric in metrics:
            vals = group[metric].astype(float)
            row[f"{metric}_mean"] = float(vals.mean())
            row[f"{metric}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            row[f"{metric}_ci95"] = float(1.96 * row[f"{metric}_std"] / np.sqrt(max(len(vals), 1)))
        parts.append(row)
    return pd.DataFrame(parts)


def best_at_target(df: pd.DataFrame, target_error: float) -> pd.DataFrame:
    rows = []
    for method, group in df.groupby("method"):
        feasible = group[group["error_mean"] <= target_error] if "error_mean" in group else group[group["error"] <= target_error]
        metric = "bytes_norm_mean" if "bytes_norm_mean" in group else "bytes_norm"
        if feasible.empty:
            chosen = group.sort_values("error_mean" if "error_mean" in group else "error").iloc[0].copy()
            chosen["target_status"] = "miss"
        else:
            chosen = feasible.sort_values(metric).iloc[0].copy()
            chosen["target_status"] = "hit"
        rows.append(chosen)
    return pd.DataFrame(rows)
