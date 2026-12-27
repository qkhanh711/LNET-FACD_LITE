from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from .workload import Workload, local_relay_demand


FRESH = -1
INACTIVE = -2


@dataclass
class PolicyOutput:
    method: str
    knob: str
    beta: float
    assignment: np.ndarray
    refresh: np.ndarray
    menu: np.ndarray
    refresh_model: str
    metadata: Dict


def _safe_divide(num: np.ndarray, den: np.ndarray, default: float = 0.0) -> np.ndarray:
    out = np.full(np.broadcast_shapes(np.shape(num), np.shape(den)), default, dtype=float)
    return np.divide(num, den, out=out, where=np.asarray(den) != 0)


def fill_menu_by_density(scores: np.ndarray, sizes: np.ndarray, memory: np.ndarray) -> np.ndarray:
    n_relays, n_objects = scores.shape
    menu = np.zeros((n_relays, n_objects), dtype=bool)
    density = _safe_divide(scores, sizes[None, :] + 1e-12)
    for r in range(n_relays):
        used = 0.0
        for o in np.argsort(-density[r]):
            if scores[r, o] <= 0:
                continue
            size = float(sizes[o])
            if used + size <= memory[r]:
                menu[r, o] = True
                used += size
    return menu


def lfu_menu(w: Workload) -> np.ndarray:
    demand = local_relay_demand(w)
    return fill_menu_by_density(demand, w.sizes, w.relay_memory)


def age_menu(w: Workload) -> np.ndarray:
    demand = local_relay_demand(w)
    return fill_menu_by_density(demand * w.mu[None, :], w.sizes, w.relay_memory)


def random_menu(w: Workload, rng: np.random.Generator) -> np.ndarray:
    menu = np.zeros((w.n_relays, w.n_objects), dtype=bool)
    for r in range(w.n_relays):
        used = 0.0
        order = rng.permutation(w.n_objects)
        for o in order:
            size = float(w.sizes[o])
            if used + size <= w.relay_memory[r]:
                menu[r, o] = True
                used += size
    return menu


def menu_preview_refresh(w: Workload, beta: float, psi_opt: np.ndarray) -> np.ndarray:
    steps = int(w.cfg["solver"].get("menu_preview_bisection_steps", 24))
    min_theta = float(w.cfg["solver"].get("min_theta", 1e-12))
    preview = np.zeros((w.n_relays, w.n_objects), dtype=float)
    gamma_pos = w.gamma > 0
    for r in range(w.n_relays):
        local = w.nearest_relay == r
        if not local.any():
            continue
        weights = np.where(local[:, None] & w.active, psi_opt * w.q, 0.0)
        active = (weights > 0) & gamma_pos
        cap = w.refresh_cap[r]
        theta = np.maximum(beta * w.sizes * w.refresh_hops[r], min_theta)

        with np.errstate(divide="ignore", invalid="ignore"):
            g0 = np.where(active, weights / w.gamma, 0.0).sum(axis=0)
            gcap = np.where(
                cap > 0,
                np.where(active, weights * w.gamma / (cap[None, :] + w.gamma) ** 2, 0.0).sum(axis=0),
                0.0,
            )

        has_benefit = active.any(axis=0) & (cap > 0)
        lower = has_benefit & (g0 <= theta)
        upper = has_benefit & (gcap >= theta)
        interior = has_benefit & ~(lower | upper)
        preview[r, upper] = cap[upper]
        if interior.any():
            lo = np.zeros(w.n_objects, dtype=float)
            hi = cap.copy()
            mask = interior
            for _ in range(steps):
                mid = 0.5 * (lo + hi)
                with np.errstate(divide="ignore", invalid="ignore"):
                    gmid = np.where(
                        active,
                        weights * w.gamma / (mid[None, :] + w.gamma) ** 2,
                        0.0,
                    ).sum(axis=0)
                move_lo = mask & (gmid > theta)
                lo = np.where(move_lo, mid, lo)
                hi = np.where(mask & ~move_lo, mid, hi)
            preview[r, mask] = 0.5 * (lo[mask] + hi[mask])
    return preview


def facd_service_menu(w: Workload, beta: float, psi_opt: np.ndarray, u_hint: Optional[np.ndarray] = None) -> np.ndarray:
    if u_hint is None:
        if w.cfg["solver"].get("menu_preview_waterfill", False):
            u_hint = menu_preview_refresh(w, beta, psi_opt)
        else:
            u_hint = np.minimum(w.refresh_cap, w.mu[None, :])
    fresh_cost = beta * w.sizes[None, :] * w.fresh_hops
    scores = np.zeros((w.n_relays, w.n_objects), dtype=float)
    for r in range(w.n_relays):
        gamma = w.gamma
        u = u_hint[r][None, :]
        risk = _safe_divide(gamma, u + gamma, default=0.0)
        relay_cost = psi_opt * risk + beta * w.sizes[None, :] * w.relay_hops[:, r][:, None]
        gain = np.maximum(fresh_cost - relay_cost, 0.0) * w.q
        scores[r] = gain.sum(axis=0)
    return fill_menu_by_density(scores, w.sizes, w.relay_memory)


def assign_nearest_cached(w: Workload, menu: np.ndarray) -> np.ndarray:
    assignment = np.full((w.n_agents, w.n_objects), FRESH, dtype=np.int16)
    assignment[~w.active] = INACTIVE
    for o in range(w.n_objects):
        cached = np.flatnonzero(menu[:, o])
        if cached.size == 0:
            continue
        chosen_local = np.argmin(w.relay_hops[:, cached], axis=1)
        chosen = cached[chosen_local]
        active_o = w.active[:, o]
        assignment[active_o, o] = chosen[active_o]
    return assignment


def poisson_risk(gamma: np.ndarray, u: np.ndarray) -> np.ndarray:
    return _safe_divide(gamma, u + gamma, default=0.0)


def periodic_risk(gamma: np.ndarray, u: np.ndarray) -> np.ndarray:
    x = _safe_divide(gamma, u, default=np.inf)
    small = x < 1e-8
    avg_fresh_factor = np.empty_like(x, dtype=float)
    avg_fresh_factor[small] = 1.0 - x[small] / 2.0 + x[small] ** 2 / 6.0
    avg_fresh_factor[~small] = _safe_divide(1.0 - np.exp(-x[~small]), x[~small], default=0.0)
    risk = 1.0 - avg_fresh_factor
    risk = np.where(u <= 0, np.where(gamma > 0, 1.0, 0.0), risk)
    return np.clip(risk, 0.0, 1.0)


def ttl_risk(gamma: np.ndarray, demand_ro: np.ndarray, ttl: np.ndarray) -> np.ndarray:
    # demand_ro and ttl are relay-object arrays; gamma is agent-object and is
    # broadcast by callers through the selected relay.
    x = gamma * ttl
    small = x < 1e-8
    stale_risk = np.empty_like(x, dtype=float)
    stale_risk[small] = x[small] / 2.0 - x[small] ** 2 / 6.0
    stale_risk[~small] = 1.0 - _safe_divide(1.0 - np.exp(-x[~small]), x[~small], default=0.0)
    stale_fraction = _safe_divide(demand_ro * ttl, 1.0 + demand_ro * ttl, default=0.0)
    return np.clip(stale_fraction * stale_risk, 0.0, 1.0)


def assign_by_priced_cost(
    w: Workload,
    menu: np.ndarray,
    refresh: np.ndarray,
    beta: float,
    psi_opt: np.ndarray,
    risk_model: str = "poisson",
    ttl_by_ro: Optional[np.ndarray] = None,
    demand_ro: Optional[np.ndarray] = None,
) -> np.ndarray:
    fresh_cost = beta * w.sizes[None, :] * w.fresh_hops
    best_cost = fresh_cost.copy()
    best = np.full((w.n_agents, w.n_objects), FRESH, dtype=np.int16)
    best[~w.active] = INACTIVE
    for r in range(w.n_relays):
        if not menu[r].any():
            continue
        allowed = menu[r][None, :]
        if risk_model == "periodic":
            risk = periodic_risk(w.gamma, refresh[r][None, :])
        elif risk_model == "ttl":
            if ttl_by_ro is None or demand_ro is None:
                raise ValueError("TTL assignment requires ttl_by_ro and demand_ro")
            risk = ttl_risk(w.gamma, demand_ro[r][None, :], ttl_by_ro[r][None, :])
        else:
            risk = poisson_risk(w.gamma, refresh[r][None, :])
        relay_cost = psi_opt * risk + beta * w.sizes[None, :] * w.relay_hops[:, r][:, None]
        relay_cost = np.where(allowed & w.active, relay_cost, np.inf)
        take = relay_cost < best_cost
        best_cost = np.where(take, relay_cost, best_cost)
        best = np.where(take, r, best)
    return best


def assign_age_cost(w: Workload, menu: np.ndarray, refresh: np.ndarray, beta: float) -> np.ndarray:
    fresh_cost = beta * w.sizes[None, :] * w.fresh_hops
    best_cost = fresh_cost.copy()
    best = np.full((w.n_agents, w.n_objects), FRESH, dtype=np.int16)
    best[~w.active] = INACTIVE
    for r in range(w.n_relays):
        raw_age = _safe_divide(w.mu[None, :], refresh[r][None, :], default=np.inf)
        relay_cost = raw_age + beta * w.sizes[None, :] * w.relay_hops[:, r][:, None]
        relay_cost = np.where(menu[r][None, :] & w.active, relay_cost, np.inf)
        take = relay_cost < best_cost
        best_cost = np.where(take, relay_cost, best_cost)
        best = np.where(take, r, best)
    return best


def _store_repair(w: Workload, assignment: np.ndarray, refresh: np.ndarray) -> np.ndarray:
    if not w.cfg["solver"].get("repair_store_budget", True):
        return refresh
    repaired = refresh.copy()
    direct_fresh = np.where(assignment == FRESH, w.q, 0.0).sum(axis=0)
    residual = np.maximum(w.store_budget - direct_fresh, 0.0)
    total_refresh = repaired.sum(axis=0)
    scale = np.ones(w.n_objects)
    overloaded = total_refresh > residual
    scale[overloaded] = _safe_divide(residual[overloaded], total_refresh[overloaded], default=0.0)
    repaired *= scale[None, :]
    return repaired


def waterfill_refresh(w: Workload, assignment: np.ndarray, menu: np.ndarray, beta: float, psi_opt: np.ndarray) -> np.ndarray:
    steps = int(w.cfg["solver"].get("waterfill_bisection_steps", 32))
    min_theta = float(w.cfg["solver"].get("min_theta", 1e-12))
    use_shadow = bool(w.cfg["solver"].get("waterfill_shadow_local_demand", False))
    cheaper_only = bool(w.cfg["solver"].get("waterfill_shadow_cheaper_only", True))
    refresh = np.zeros((w.n_relays, w.n_objects), dtype=float)
    gamma_pos = w.gamma > 0
    for r in range(w.n_relays):
        assigned_r = assignment == r
        candidates = assigned_r
        if use_shadow:
            local = (w.nearest_relay == r)[:, None] & menu[r][None, :] & w.active
            if cheaper_only:
                relay_bytes = w.sizes[None, :] * w.relay_hops[:, r][:, None]
                fresh_bytes = w.sizes[None, :] * w.fresh_hops
                local = local & (relay_bytes <= fresh_bytes)
            candidates = assigned_r | local
        if not candidates.any():
            continue
        weights = np.where(candidates, psi_opt * w.q, 0.0)
        active = (weights > 0) & gamma_pos
        cap = np.where(menu[r], w.refresh_cap[r], 0.0)
        theta = np.maximum(beta * w.sizes * w.refresh_hops[r], min_theta)

        with np.errstate(divide="ignore", invalid="ignore"):
            g0_terms = np.where(active, weights / w.gamma, 0.0)
            g0 = g0_terms.sum(axis=0)
            gcap = np.where(
                cap > 0,
                np.where(active, weights * w.gamma / (cap[None, :] + w.gamma) ** 2, 0.0).sum(axis=0),
                0.0,
            )

        has_benefit = active.any(axis=0) & (cap > 0)
        lower = has_benefit & (g0 <= theta)
        upper = has_benefit & (gcap >= theta)
        interior = has_benefit & ~(lower | upper)
        refresh[r, upper] = cap[upper]
        if interior.any():
            lo = np.zeros(w.n_objects, dtype=float)
            hi = cap.copy()
            mask = interior
            for _ in range(steps):
                mid = 0.5 * (lo + hi)
                with np.errstate(divide="ignore", invalid="ignore"):
                    gmid = np.where(
                        active,
                        weights * w.gamma / (mid[None, :] + w.gamma) ** 2,
                        0.0,
                    ).sum(axis=0)
                move_lo = mask & (gmid > theta)
                move_hi = mask & ~move_lo
                lo = np.where(move_lo, mid, lo)
                hi = np.where(move_hi, mid, hi)
            refresh[r, mask] = 0.5 * (lo[mask] + hi[mask])
    return _store_repair(w, assignment, refresh)


def run_wf_policy(
    w: Workload,
    method: str,
    beta: float,
    menu_kind: str,
    psi_opt: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    static_refresh: Optional[np.ndarray] = None,
    risk_model: str = "poisson",
) -> PolicyOutput:
    if psi_opt is None:
        psi_opt = w.psi_true
    if rng is None:
        rng = np.random.default_rng(w.seed)

    if menu_kind == "lfu":
        menu = lfu_menu(w)
    elif menu_kind == "age":
        menu = age_menu(w)
    elif menu_kind == "random":
        menu = random_menu(w, rng)
    elif menu_kind == "facd":
        menu = facd_service_menu(w, beta, psi_opt)
    else:
        raise ValueError(f"unknown menu kind: {menu_kind}")

    if static_refresh is not None:
        refresh = np.where(menu, np.minimum(static_refresh, w.refresh_cap), 0.0)
        assignment = assign_by_priced_cost(w, menu, refresh, beta, psi_opt, risk_model=risk_model)
        refresh = _store_repair(w, assignment, refresh)
        return PolicyOutput(method, f"beta={beta:g}", beta, assignment, refresh, menu, risk_model, {"menu_kind": menu_kind})

    if w.cfg["solver"].get("initial_preview_waterfill", False):
        refresh = np.where(menu, np.minimum(menu_preview_refresh(w, beta, psi_opt), w.refresh_cap), 0.0)
    else:
        refresh = np.where(menu, np.minimum(w.mu[None, :], w.refresh_cap), 0.0)
    assignment = assign_by_priced_cost(w, menu, refresh, beta, psi_opt)
    for it in range(int(w.cfg["solver"]["facd_iterations"])):
        refresh = waterfill_refresh(w, assignment, menu, beta, psi_opt)
        assignment = assign_by_priced_cost(w, menu, refresh, beta, psi_opt)
        if menu_kind == "facd" and (it + 1) % int(w.cfg["solver"].get("menu_refresh_period", 3)) == 0:
            menu = facd_service_menu(w, beta, psi_opt, refresh)
            refresh = np.where(menu, refresh, 0.0)
            assignment = assign_by_priced_cost(w, menu, refresh, beta, psi_opt)
    return PolicyOutput(method, f"beta={beta:g}", beta, assignment, refresh, menu, "poisson", {"menu_kind": menu_kind})


def always_fresh(w: Workload) -> PolicyOutput:
    assignment = np.full((w.n_agents, w.n_objects), FRESH, dtype=np.int16)
    assignment[~w.active] = INACTIVE
    refresh = np.zeros((w.n_relays, w.n_objects), dtype=float)
    menu = np.zeros((w.n_relays, w.n_objects), dtype=bool)
    return PolicyOutput("always_fresh", "none", 0.0, assignment, refresh, menu, "fresh", {})


def no_relay(w: Workload) -> PolicyOutput:
    out = always_fresh(w)
    out.method = "no_relay"
    return out


def round_broadcast(w: Workload, round_seconds: float) -> PolicyOutput:
    menu = lfu_menu(w)
    assignment = assign_nearest_cached(w, menu)
    refresh = np.where(menu, 1.0 / float(round_seconds), 0.0)
    refresh = np.minimum(refresh, w.refresh_cap)
    refresh = _store_repair(w, assignment, refresh)
    return PolicyOutput("round_broadcast", f"T={round_seconds:g}", 0.0, assignment, refresh, menu, "periodic", {})


def lfu_periodic(w: Workload, xi: float) -> PolicyOutput:
    menu = lfu_menu(w)
    assignment = assign_nearest_cached(w, menu)
    refresh = np.where(menu, float(xi) * w.mu[None, :], 0.0)
    refresh = np.minimum(refresh, w.refresh_cap)
    refresh = _store_repair(w, assignment, refresh)
    return PolicyOutput("lfu_periodic", f"xi={xi:g}", 0.0, assignment, refresh, menu, "periodic", {})


def lfu_ttl(w: Workload, tau: float) -> PolicyOutput:
    menu = lfu_menu(w)
    assignment = assign_nearest_cached(w, menu)
    demand = local_relay_demand(w)
    ttl_obj = _safe_divide(float(tau), w.mu, default=np.inf)
    ttl = np.where(menu, ttl_obj[None, :], 0.0)
    refresh = np.where(menu, _safe_divide(demand, 1.0 + demand * ttl, default=0.0), 0.0)
    refresh = np.minimum(refresh, w.refresh_cap)
    refresh = _store_repair(w, assignment, refresh)
    return PolicyOutput(
        "lfu_ttl",
        f"tau={tau:g}",
        0.0,
        assignment,
        refresh,
        menu,
        "ttl",
        {"ttl": ttl, "demand_ro": demand},
    )


def age_only_wf(w: Workload, beta: float) -> PolicyOutput:
    menu = age_menu(w)
    demand = local_relay_demand(w)
    theta = np.maximum(beta * w.sizes[None, :] * w.refresh_hops, float(w.cfg["solver"].get("min_theta", 1e-12)))
    refresh = np.sqrt(_safe_divide(demand * w.mu[None, :], theta, default=0.0))
    refresh = np.where(menu, np.minimum(refresh, w.refresh_cap), 0.0)
    assignment = assign_age_cost(w, menu, refresh, beta)
    refresh = _store_repair(w, assignment, refresh)
    return PolicyOutput("age_only_wf", f"beta={beta:g}", beta, assignment, refresh, menu, "poisson", {"menu_kind": "age"})


def popmenu_wf(w: Workload, beta: float) -> PolicyOutput:
    return run_wf_policy(w, "popmenu_wf", beta, "lfu")


def facd_lite(w: Workload, beta: float) -> PolicyOutput:
    return run_wf_policy(w, "facd_lite", beta, "facd")


def randommenu_wf(w: Workload, beta: float, rng: np.random.Generator) -> PolicyOutput:
    return run_wf_policy(w, "randommenu_wf", beta, "random", rng=rng)


def facd_no_dag(w: Workload, beta: float) -> PolicyOutput:
    return run_wf_policy(w, "facd_no_dag", beta, "facd", psi_opt=w.psi_nodag)


def facd_no_wf(w: Workload, beta: float, xi: float) -> PolicyOutput:
    static = float(xi) * w.mu[None, :] * np.ones((w.n_relays, w.n_objects))
    return run_wf_policy(
        w,
        "facd_no_wf",
        beta,
        "facd",
        static_refresh=static,
        risk_model="periodic",
    )


def greedy_menu_static_u(w: Workload, beta: float) -> PolicyOutput:
    static = w.mu[None, :] * np.ones((w.n_relays, w.n_objects))
    return run_wf_policy(
        w,
        "greedy_menu_static_u",
        beta,
        "facd",
        static_refresh=static,
        risk_model="periodic",
    )


def iter_policy_grid(w: Workload, cfg: Dict, methods: Iterable[str], seed: int) -> List[PolicyOutput]:
    outputs: List[PolicyOutput] = []
    beta_grid = [float(x) for x in cfg["solver"]["beta_grid"]]
    rng = np.random.default_rng(seed + 99991)
    for method in methods:
        if method == "always_fresh":
            outputs.append(always_fresh(w))
        elif method == "no_relay":
            outputs.append(no_relay(w))
        elif method == "round_broadcast":
            for val in cfg["baselines"]["round_broadcast"]["round_seconds"]:
                outputs.append(round_broadcast(w, float(val)))
        elif method == "lfu_ttl":
            for val in cfg["baselines"]["lfu_ttl"]["tau_values"]:
                outputs.append(lfu_ttl(w, float(val)))
        elif method == "lfu_periodic":
            for val in cfg["baselines"]["lfu_periodic"]["xi_values"]:
                outputs.append(lfu_periodic(w, float(val)))
        elif method == "age_only_wf":
            for beta in beta_grid:
                outputs.append(age_only_wf(w, beta))
        elif method == "popmenu_wf":
            for beta in beta_grid:
                outputs.append(popmenu_wf(w, beta))
        elif method == "facd_lite":
            for beta in beta_grid:
                outputs.append(facd_lite(w, beta))
        elif method == "randommenu_wf":
            for beta in beta_grid:
                outputs.append(randommenu_wf(w, beta, rng))
        elif method == "facd_no_dag":
            for beta in beta_grid:
                outputs.append(facd_no_dag(w, beta))
        elif method == "facd_no_wf":
            for beta in beta_grid:
                for xi in cfg["baselines"]["facd_no_wf"]["xi_values"]:
                    out = facd_no_wf(w, beta, float(xi))
                    out.knob = f"beta={beta:g},xi={float(xi):g}"
                    outputs.append(out)
        elif method == "greedy_menu_static_u":
            for beta in beta_grid:
                outputs.append(greedy_menu_static_u(w, beta))
        else:
            raise ValueError(f"unknown method: {method}")
    return outputs
