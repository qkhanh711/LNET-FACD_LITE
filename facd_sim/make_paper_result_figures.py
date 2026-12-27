#!/usr/bin/env python3
from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-facd")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SIM_DIR = Path(__file__).resolve().parent
ROOT = SIM_DIR.parent
RUN_CANDIDATES = [
    SIM_DIR / "experiment_runs" / "full_lnet",
    ROOT / "experiment_runs" / "full_lnet",
]
RUN = next(
    (
        run
        for run in RUN_CANDIDATES
        if (run / "tables" / "figure4_scaling_target.csv").exists()
    ),
    RUN_CANDIDATES[0],
)
OUT_DIRS = [
    RUN / "figures",
]


METHOD_LABELS = {
    "always_fresh": "Always-Fresh",
    "round_broadcast": "Round",
    "lfu_ttl": "LFU-TTL",
    "lfu_periodic": "Periodic",
    "age_only_wf": "Age-WF",
    "popmenu_wf": "PopMenu-WF",
    "facd_lite": "FACD-Lite",
    "facd_no_dag": "NoDAG",
    "facd_no_wf": "NoWF",
    "greedy_menu_static_u": "Static-$u$",
    "randommenu_wf": "RandomMenu",
    "no_relay": "NoRelay",
}


COLORS = {
    "facd_lite": "#2f6f9f",
    "lfu_ttl": "#59a14f",
    "lfu_periodic": "#f28e2b",
    "round_broadcast": "#e15759",
    "age_only_wf": "#b07aa1",
    "popmenu_wf": "#edc948",
    "always_fresh": "#7f7f7f",
    "facd_no_dag": "#76b7b2",
    "facd_no_wf": "#ff9da7",
    "greedy_menu_static_u": "#9c755f",
    "randommenu_wf": "#bab0ac",
    "no_relay": "#4e4e4e",
}


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "axes.labelsize": 9,
            "axes.titlesize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "figure.titlesize": 10,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    )


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.10,
        1.06,
        label,
        transform=ax.transAxes,
        fontsize=10,
        fontweight="bold",
        va="top",
        ha="left",
    )


def plot_exp1(ax: plt.Axes) -> None:
    df = pd.read_csv(RUN / "raw" / "figure1_transform.csv")
    wf = pd.read_csv(RUN / "raw" / "figure1_waterfill.csv")
    sub = df[(np.isclose(df["mu"], 1.0 / 60.0)) & (df["kappa"].isin([0.05, 0.2, 1.0]))].copy()
    for kappa, group in sub.groupby("kappa"):
        group = group.sort_values("u_over_mu")
        ax.plot(group["u_over_mu"], group["theory"], linewidth=1.2, label=rf"$\kappa={kappa:g}$")
        ax.scatter(group["u_over_mu"], group["empirical"], s=12, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel(r"refresh ratio $u/\mu$")
    ax.set_ylabel(r"risk $\mathcal{I}(u)$")
    ax.set_title("Exp. 1: transform validation")
    ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, loc="upper right")
    max_rel = df["rel_error"].max()
    max_gap = wf["objective_gap"].abs().max()
    ax.text(
        0.03,
        0.05,
        rf"max rel. err. $={max_rel:.3f}$" + "\n" + rf"WF gap $={max_gap:.1e}$",
        transform=ax.transAxes,
        fontsize=7.5,
        bbox={"facecolor": "white", "edgecolor": "0.75", "linewidth": 0.4, "pad": 2.0},
    )
    panel_label(ax, "(a)")


def plot_exp2(ax: plt.Axes) -> None:
    nd = pd.read_csv(RUN / "tables" / "figure2_frontier_nondominated.csv")
    order = ["facd_lite", "popmenu_wf", "lfu_ttl", "lfu_periodic", "round_broadcast", "age_only_wf", "always_fresh"]
    for method in order:
        group = nd[nd["method"] == method].sort_values("bytes_norm_mean")
        if group.empty:
            continue
        ax.plot(
            group["bytes_norm_mean"],
            group["error_mean"],
            marker="o",
            markersize=2.5,
            linewidth=1.2,
            color=COLORS.get(method),
            label=METHOD_LABELS.get(method, method),
        )
    ax.set_xlabel("normalized bytes")
    ax.set_ylabel("workflow error")
    ax.set_title("Exp. 2: byte-error frontier")
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, ncol=2, loc="upper right")
    panel_label(ax, "(b)")


def plot_exp3(ax: plt.Axes) -> None:
    df = pd.read_csv(RUN / "tables" / "figure3_ablation_target.csv").sort_values("bytes_norm_mean")
    methods = df["method"].tolist()
    labels = [METHOD_LABELS.get(m, m) for m in methods]
    x = np.arange(len(df))
    colors = [COLORS.get(m, "#7f7f7f") for m in methods]
    ax.bar(
        x,
        df["bytes_norm_mean"],
        yerr=df["bytes_norm_ci95"],
        color=colors,
        edgecolor="black",
        linewidth=0.4,
        capsize=2.0,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("normalized bytes at target")
    ax.set_title("Exp. 3: component ablation")
    ax.set_ylim(0.70, 1.03)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
    facd = df[df["method"] == "facd_lite"].iloc[0]
    nodag = df[df["method"] == "facd_no_dag"].iloc[0]
    gap = float(nodag["bytes_norm_mean"] - facd["bytes_norm_mean"])
    ax.text(
        0.03,
        0.92,
        rf"NoDAG-FACD $={gap:.4f}$",
        transform=ax.transAxes,
        fontsize=7.5,
        bbox={"facecolor": "white", "edgecolor": "0.75", "linewidth": 0.4, "pad": 2.0},
    )
    panel_label(ax, "(a)")


def build_scaling_saving_table(df: pd.DataFrame) -> pd.DataFrame:
    baseline_methods = ["lfu_ttl", "lfu_periodic", "age_only_wf", "popmenu_wf"]
    rows = []
    for alpha in sorted(df["popularity_alpha"].unique()):
        sub_alpha = df[df["popularity_alpha"] == alpha]
        for n_agents in sorted(sub_alpha["n_agents"].unique()):
            sub = sub_alpha[sub_alpha["n_agents"] == n_agents]
            facd_rows = sub[sub["method"] == "facd_lite"]
            base_rows = sub[sub["method"].isin(baseline_methods)].sort_values("bytes_norm_mean")
            if facd_rows.empty or base_rows.empty:
                continue
            facd = float(facd_rows["bytes_norm_mean"].iloc[0])
            best_base = float(base_rows["bytes_norm_mean"].iloc[0])
            rows.append(
                {
                    "alpha": float(alpha),
                    "n_agents": int(n_agents),
                    "facd_bytes": facd,
                    "best_non_facd_bytes": best_base,
                    "best_non_facd_method": str(base_rows["method"].iloc[0]),
                    "saving_pct": 100.0 * (best_base - facd) / best_base,
                }
            )
    return pd.DataFrame(rows)


def plot_exp4(ax: plt.Axes) -> None:
    df = pd.read_csv(RUN / "tables" / "figure4_scaling_target.csv")
    saving = build_scaling_saving_table(df)
    max_n = int(saving["n_agents"].max())
    for alpha in sorted(saving["alpha"].unique()):
        group = saving[saving["alpha"] == alpha].sort_values("n_agents")
        ax.plot(
            group["n_agents"],
            group["saving_pct"],
            marker="o",
            linewidth=1.3,
            markersize=3.0,
            label=rf"$\alpha={alpha:g}$",
        )
        last = group[group["n_agents"] == max_n].iloc[0]
        ax.scatter([last["n_agents"]], [last["saving_pct"]], s=28, zorder=4)
        ax.annotate(
            f"{last['saving_pct']:.1f}%\n{last['facd_bytes']:.3f}/{last['best_non_facd_bytes']:.3f}",
            xy=(last["n_agents"], last["saving_pct"]),
            xytext=(5, 0),
            textcoords="offset points",
            fontsize=6.2,
            va="center",
        )
    ax.axhline(0.0, color="black", linewidth=0.7)
    ax.set_xscale("log")
    ax.set_xlim(20, max_n * 1.9)
    ax.set_ylim(0.0, max(8.0, float(saving["saving_pct"].max()) + 1.0))
    ax.set_xlabel("agents $N$")
    ax.set_ylabel(r"saving over best non-FACD (%)")
    ax.set_title("Exp. 4: scaling vs. best baseline")
    ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
    ax.legend(frameon=False, loc="lower left")
    panel_label(ax, "(b)")

def save(fig: plt.Figure, stem: str) -> None:
    for out_dir in OUT_DIRS:
        out_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"{stem}.{ext}", bbox_inches="tight", dpi=300)


def main() -> None:
    configure_matplotlib()

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), constrained_layout=True)
    plot_exp1(axes[0])
    plot_exp2(axes[1])
    save(fig, "facd_results_exp12")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.35, 2.85), constrained_layout=True)
    plot_exp3(axes[0])
    plot_exp4(axes[1])
    save(fig, "facd_results_exp34")
    plt.close(fig)


if __name__ == "__main__":
    main()
