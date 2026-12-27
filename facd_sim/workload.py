from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np


@dataclass
class Workload:
    seed: int
    cfg: Dict
    n_agents: int
    n_objects: int
    n_stores: int
    n_relays: int
    source: np.ndarray
    sizes: np.ndarray
    mu: np.ndarray
    active: np.ndarray
    q: np.ndarray
    kappa: np.ndarray
    gamma: np.ndarray
    psi_true: np.ndarray
    psi_nodag: np.ndarray
    workflow_weight: np.ndarray
    fresh_hops: np.ndarray
    relay_hops: np.ndarray
    refresh_hops: np.ndarray
    nearest_relay: np.ndarray
    relay_memory: np.ndarray
    refresh_cap: np.ndarray
    store_budget: np.ndarray
    always_fresh_hop_bytes: float
    always_fresh_store_bytes: float
    error_denominator: float
    object_popularity_alpha: float
    scoring_horizon: float

    @property
    def demand_by_object(self) -> np.ndarray:
        return self.q.sum(axis=0)

    @property
    def active_pairs(self) -> int:
        return int(self.active.sum())


def _log_uniform(rng: np.random.Generator, low: float, high: float, size) -> np.ndarray:
    return np.exp(rng.uniform(np.log(low), np.log(high), size=size))


def _sample_active_objects(
    rng: np.random.Generator,
    n_agents: int,
    n_objects: int,
    probs: np.ndarray,
    k_mean: float,
    k_clip: Tuple[int, int],
    agent_probs: np.ndarray | None = None,
) -> np.ndarray:
    active = np.zeros((n_agents, n_objects), dtype=bool)
    low, high = int(k_clip[0]), int(k_clip[1])
    for a in range(n_agents):
        k = int(np.clip(rng.poisson(k_mean), low, high))
        k = min(k, n_objects)
        p = probs if agent_probs is None else agent_probs[a]
        chosen = rng.choice(n_objects, size=k, replace=False, p=p)
        active[a, chosen] = True
    return active


def _unit_interval(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    span = float(np.max(x) - np.min(x))
    if span <= 1e-12:
        return np.zeros_like(x, dtype=float)
    return (x - float(np.min(x))) / span


def _workflow_weights(rng: np.random.Generator, n_agents: int, cfg: Dict) -> np.ndarray:
    expected = float(cfg["workflow_expected_out_degree"])
    weight_low, weight_high = cfg["workflow_weight_range"]
    if n_agents <= 1:
        return np.ones(n_agents)
    future_avg = max((n_agents - 1) / 2.0, 1.0)
    edge_prob = min(expected / future_avg, 1.0)
    children = [[] for _ in range(n_agents)]
    weights = [[] for _ in range(n_agents)]
    for a in range(n_agents - 1):
        future = np.arange(a + 1, n_agents)
        mask = rng.random(future.size) < edge_prob
        if mask.any():
            dst = future[mask]
            children[a] = dst.tolist()
            weights[a] = rng.uniform(weight_low, weight_high, size=dst.size).tolist()
    psi = np.ones(n_agents, dtype=float)
    for a in range(n_agents - 1, -1, -1):
        if children[a]:
            psi[a] += float(np.dot(np.asarray(weights[a]), psi[np.asarray(children[a], dtype=int)]))
    power = float(cfg.get("workflow_weight_power", 1.0))
    if abs(power - 1.0) > 1e-12:
        psi = np.maximum(psi, 0.0) ** power
    if cfg.get("normalize_workflow_weights", True):
        mean = float(np.mean(psi))
        if mean > 0:
            psi = psi / mean
    return psi


def _workflow_object_probabilities(
    rng: np.random.Generator,
    base_probs: np.ndarray,
    workflow_weight: np.ndarray,
    cfg: Dict,
) -> np.ndarray | None:
    corr = float(cfg.get("workflow_object_correlation", 0.0))
    frac = float(cfg.get("workflow_critical_object_fraction", 0.0))
    if corr <= 0.0 or frac <= 0.0:
        return None

    n_objects = int(base_probs.size)
    n_critical = max(1, min(n_objects, int(round(frac * n_objects))))
    mode = str(cfg.get("workflow_critical_object_mode", "midtail"))
    uniform_pool = False
    if mode == "head":
        pool = np.arange(max(n_critical, int(0.25 * n_objects)))
    elif mode == "random":
        pool = np.arange(n_objects)
    elif mode == "random_uniform":
        pool = np.arange(n_objects)
        uniform_pool = True
    elif mode == "tail_uniform":
        start = min(n_objects - 1, max(0, int(0.55 * n_objects)))
        pool = np.arange(start, n_objects)
        uniform_pool = True
    else:
        start = min(n_objects - 1, max(0, int(0.25 * n_objects)))
        pool = np.arange(start, n_objects)

    if uniform_pool:
        pool_p = np.full(pool.size, 1.0 / max(pool.size, 1), dtype=float)
    else:
        pool_p = base_probs[pool].astype(float)
        pool_p = pool_p / pool_p.sum()
    critical = rng.choice(pool, size=min(n_critical, pool.size), replace=False, p=pool_p)
    critical_probs = np.zeros_like(base_probs, dtype=float)
    critical_probs[critical] = base_probs[critical]
    critical_probs = critical_probs / critical_probs.sum()

    score = _unit_interval(workflow_weight)
    score = score ** float(cfg.get("workflow_criticality_power", 1.0))
    mix = np.clip(corr * score, 0.0, 1.0)
    agent_probs = (1.0 - mix[:, None]) * base_probs[None, :] + mix[:, None] * critical_probs[None, :]
    agent_probs = agent_probs / agent_probs.sum(axis=1, keepdims=True)
    return agent_probs


def _query_workflow_multiplier(workflow_weight: np.ndarray, cfg: Dict) -> np.ndarray:
    power = float(cfg.get("workflow_query_weight_power", 0.0))
    if abs(power) <= 1e-12:
        return np.ones_like(workflow_weight, dtype=float)
    base = np.maximum(workflow_weight / max(float(np.mean(workflow_weight)), 1e-12), 1e-9)
    mult = base ** power
    clip_low, clip_high = cfg.get("workflow_query_multiplier_clip", [0.25, 4.0])
    mult = np.clip(mult, float(clip_low), float(clip_high))
    mean = float(np.mean(mult))
    if mean > 0:
        mult = mult / mean
    return mult


def _path_hops(rng: np.random.Generator, n_agents: int, n_objects: int, n_stores: int, n_relays: int, source: np.ndarray):
    agent_xy = rng.random((n_agents, 2))
    store_xy = rng.random((n_stores, 2))
    relay_xy = rng.random((n_relays, 2))

    relay_hops = 1.0 + 5.0 * np.linalg.norm(agent_xy[:, None, :] - relay_xy[None, :, :], axis=2)
    store_agent = 1.5 + 6.0 * np.linalg.norm(agent_xy[:, None, :] - store_xy[None, :, :], axis=2)
    store_relay = 1.0 + 4.0 * np.linalg.norm(relay_xy[:, None, :] - store_xy[None, :, :], axis=2)

    fresh_hops = store_agent[:, source]
    refresh_hops = store_relay[:, source]
    nearest_relay = np.argmin(relay_hops, axis=1)
    return fresh_hops, relay_hops, refresh_hops, nearest_relay


def generate_workload(cfg: Dict, seed: int, n_agents: int | None = None, alpha: float | None = None) -> Workload:
    wc = cfg["workload"]
    rng = np.random.default_rng(int(seed))
    n_agents = int(n_agents if n_agents is not None else wc["agents"])
    n_objects = int(wc["objects"])
    n_stores = int(wc["stores"])
    n_relays = int(wc["relays"])
    alpha = float(alpha if alpha is not None else wc["popularity_alpha"])

    source = rng.integers(0, n_stores, size=n_objects)
    ranks = np.arange(1, n_objects + 1, dtype=float)
    probs = ranks ** (-alpha)
    probs = probs / probs.sum()

    size_low, size_high = wc["object_size_kb_clip"]
    sizes = rng.lognormal(
        mean=np.log(float(wc["object_size_kb_lognormal_median"])),
        sigma=float(wc["object_size_lognormal_sigma"]),
        size=n_objects,
    )
    sizes = np.clip(sizes, float(size_low), float(size_high))

    mu_low, mu_high = wc["mutation_rate_range"]
    mu = _log_uniform(rng, float(mu_low), float(mu_high), n_objects)

    workflow_weight = _workflow_weights(rng, n_agents, wc)
    agent_probs = _workflow_object_probabilities(rng, probs, workflow_weight, wc)

    active = _sample_active_objects(
        rng,
        n_agents,
        n_objects,
        probs,
        float(wc["active_objects_poisson"]),
        tuple(wc["active_objects_clip"]),
        agent_probs=agent_probs,
    )
    q = np.zeros((n_agents, n_objects), dtype=float)
    q_low, q_high = wc["query_rate_range"]
    q[active] = _log_uniform(rng, float(q_low), float(q_high), int(active.sum()))
    q *= _query_workflow_multiplier(workflow_weight, wc)[:, None]

    kappa = np.zeros_like(q)
    k_low, k_high = wc["kappa_range"]
    kappa[active] = _log_uniform(rng, float(k_low), float(k_high), int(active.sum()))
    gamma = mu[None, :] * (1.0 - np.exp(-kappa))

    psi_true = active.astype(float) * workflow_weight[:, None]
    psi_nodag = active.astype(float)

    fresh_hops, relay_hops, refresh_hops, nearest_relay = _path_hops(
        rng, n_agents, n_objects, n_stores, n_relays, source
    )

    relay_memory = np.full(n_relays, float(wc["relay_memory_fraction"]) * float(sizes.sum()))
    refresh_cap = float(wc["refresh_cap_multiplier"]) * mu[None, :] * np.ones((n_relays, n_objects))
    demand_by_object = q.sum(axis=0)
    store_budget = float(wc["store_budget_factor"]) * demand_by_object

    always_fresh_hop_bytes = float(np.sum(q * sizes[None, :] * fresh_hops))
    always_fresh_store_bytes = float(np.sum(sizes * demand_by_object))
    error_denominator = float(np.sum(psi_true * q))
    if always_fresh_hop_bytes <= 0 or always_fresh_store_bytes <= 0 or error_denominator <= 0:
        raise ValueError("generated empty workload; adjust workload parameters")

    return Workload(
        seed=int(seed),
        cfg=cfg,
        n_agents=n_agents,
        n_objects=n_objects,
        n_stores=n_stores,
        n_relays=n_relays,
        source=source,
        sizes=sizes,
        mu=mu,
        active=active,
        q=q,
        kappa=kappa,
        gamma=gamma,
        psi_true=psi_true,
        psi_nodag=psi_nodag,
        workflow_weight=workflow_weight,
        fresh_hops=fresh_hops,
        relay_hops=relay_hops,
        refresh_hops=refresh_hops,
        nearest_relay=nearest_relay,
        relay_memory=relay_memory,
        refresh_cap=refresh_cap,
        store_budget=store_budget,
        always_fresh_hop_bytes=always_fresh_hop_bytes,
        always_fresh_store_bytes=always_fresh_store_bytes,
        error_denominator=error_denominator,
        object_popularity_alpha=alpha,
        scoring_horizon=float(wc["scoring_horizon_seconds"]),
    )


def local_relay_demand(w: Workload) -> np.ndarray:
    demand = np.zeros((w.n_relays, w.n_objects), dtype=float)
    np.add.at(demand, w.nearest_relay, w.q)
    return demand
