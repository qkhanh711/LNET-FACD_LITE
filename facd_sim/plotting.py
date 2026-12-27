from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-facd")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8,
            "figure.figsize": (7.0, 4.6),
        }
    )


def plot_figure1(dirs: Dict[str, Path], cfg: Dict) -> None:
    _style()
    df = pd.read_csv(dirs["raw"] / "figure1_transform.csv")
    wf = pd.read_csv(dirs["raw"] / "figure1_waterfill.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    for (mu, kappa), group in df.groupby(["mu", "kappa"]):
        label = f"mu={mu:.3g}, k={kappa:g}"
        group = group.sort_values("u_over_mu")
        ax.plot(group["u_over_mu"], group["theory"], linewidth=1.3, alpha=0.75)
        ax.scatter(group["u_over_mu"], group["empirical"], s=13, label=label, alpha=0.75)
    ax.set_xscale("log")
    ax.set_xlabel("u / mu")
    ax.set_ylabel("risk transform")
    ax.set_title("Poisson-refresh transform")
    ax.legend(ncol=2, frameon=True)

    ax = axes[1]
    ax.plot(wf["W_over_theta"], wf["closed"], label="closed form")
    ax.plot(wf["W_over_theta"], wf["brute"], linestyle="--", label="grid brute force")
    ax.set_xscale("log")
    ax.set_xlabel("W / theta")
    ax.set_ylabel("u*")
    ax.set_title("Water-filling check")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(dirs["figures"] / f"figure1_transform_waterfill.{cfg['plotting']['format']}", dpi=int(cfg["plotting"]["dpi"]))
    plt.close(fig)


def plot_figure2(dirs: Dict[str, Path], cfg: Dict) -> None:
    _style()
    path = dirs["tables"] / "figure2_frontier_nondominated.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for method, group in df.groupby("method"):
        group = group.sort_values("bytes_norm_mean")
        ax.plot(group["bytes_norm_mean"], group["error_mean"], marker="o", linewidth=1.6, markersize=3.2, label=method)
    ax.axhline(float(cfg["solver"]["target_error"]), color="black", linestyle=":", linewidth=1.1)
    ax.set_xlabel("Bytes / Always-Fresh")
    ax.set_ylabel("workflow error")
    ax.set_title("Byte-error frontier")
    ax.legend(frameon=True, ncol=2)
    fig.tight_layout()
    fig.savefig(dirs["figures"] / f"figure2_frontier.{cfg['plotting']['format']}", dpi=int(cfg["plotting"]["dpi"]))
    plt.close(fig)


def plot_figure3(dirs: Dict[str, Path], cfg: Dict) -> None:
    _style()
    path = dirs["tables"] / "figure3_ablation_target.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    order = df.sort_values("bytes_norm_mean")["method"].tolist()
    df = df.set_index("method").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    colors = ["#4c78a8" if s == "hit" else "#bab0ac" for s in df["target_status"]]
    ax.bar(df["method"], df["bytes_norm_mean"], yerr=df.get("bytes_norm_ci95", None), color=colors, edgecolor="#333333", linewidth=0.5)
    ax.set_ylabel("Bytes / Always-Fresh at target")
    ax.set_title("Component ablation")
    ax.tick_params(axis="x", rotation=35)
    for i, row in df.iterrows():
        ax.text(i, row["bytes_norm_mean"], row["target_status"], ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(dirs["figures"] / f"figure3_ablation.{cfg['plotting']['format']}", dpi=int(cfg["plotting"]["dpi"]))
    plt.close(fig)


def plot_figure3b(dirs: Dict[str, Path], cfg: Dict) -> None:
    _style()
    path = dirs["tables"] / "figure3b_dag_sensitivity_target.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
    ax = axes[0]
    for method, group in df.groupby("method"):
        group = group.sort_values("workflow_object_correlation")
        ax.errorbar(
            group["workflow_object_correlation"],
            group["bytes_norm_mean"],
            yerr=group.get("bytes_norm_ci95", None),
            marker="o",
            linewidth=1.5,
            markersize=3.6,
            capsize=2,
            label=method,
        )
    ax.set_xlabel("workflow-object correlation")
    ax.set_ylabel("Bytes / Always-Fresh at target")
    ax.set_title("DAG sensitivity at target error")
    ax.legend(frameon=True)

    pivot = df.pivot_table(
        index="workflow_object_correlation",
        columns="method",
        values="bytes_norm_mean",
        aggfunc="first",
    )
    ax = axes[1]
    if {"facd_lite", "facd_no_dag"}.issubset(set(pivot.columns)):
        gap = pivot["facd_no_dag"] - pivot["facd_lite"]
        ax.bar(gap.index.astype(float), gap.values, width=0.11, color="#59a14f", edgecolor="#333333", linewidth=0.5)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("workflow-object correlation")
    ax.set_ylabel("NoDAG - FACD bytes")
    ax.set_title("Value of DAG weighting")
    fig.tight_layout()
    fig.savefig(dirs["figures"] / f"figure3b_dag_sensitivity.{cfg['plotting']['format']}", dpi=int(cfg["plotting"]["dpi"]))
    plt.close(fig)


def plot_figure4(dirs: Dict[str, Path], cfg: Dict) -> None:
    _style()
    path = dirs["tables"] / "figure4_scaling_target.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    alphas = sorted(df["popularity_alpha"].unique())
    fig, axes = plt.subplots(1, len(alphas), figsize=(5.0 * len(alphas), 4.3), sharey=True)
    if len(alphas) == 1:
        axes = [axes]
    for ax, alpha in zip(axes, alphas):
        sub = df[df["popularity_alpha"] == alpha]
        for method, group in sub.groupby("method"):
            group = group.sort_values("n_agents")
            ax.plot(group["n_agents"], group["bytes_norm_mean"], marker="o", linewidth=1.4, markersize=3.2, label=method)
        ax.set_xscale("log")
        ax.set_title(f"Zipf alpha={alpha:g}")
        ax.set_xlabel("agents")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel("least bytes at target")
    axes[-1].legend(frameon=True, fontsize=7)
    fig.tight_layout()
    fig.savefig(dirs["figures"] / f"figure4_scaling.{cfg['plotting']['format']}", dpi=int(cfg["plotting"]["dpi"]))
    plt.close(fig)


def plot_figure5(dirs: Dict[str, Path], cfg: Dict) -> None:
    _style()
    path = dirs["tables"] / "figure5_burst_aggregate.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    # Use a readable slice for the paper figure; the full grid remains in CSV.
    damping = sorted(df["damping"].unique())[0]
    delay = sorted(df["price_delay"].unique())[0]
    rho = sorted(df["burst_multiplier"].unique())[-1]
    sub = df[(df["damping"] == damping) & (df["price_delay"] == delay) & (df["burst_multiplier"] == rho)]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.8), sharex=True)
    for method, group in sub.groupby("method"):
        group = group.sort_values("round")
        axes[0].plot(group["round"], group["objective_mean"], label=method)
        axes[1].plot(group["round"], group["capacity_violation_mean"], label=method)
    axes[0].set_ylabel("objective")
    axes[1].set_ylabel("capacity violation")
    axes[1].set_xlabel("round")
    axes[0].set_title(f"Burst stress slice: rho={rho:g}, delay={delay}, damping={damping:g}")
    axes[0].legend(frameon=True, ncol=3)
    fig.tight_layout()
    fig.savefig(dirs["figures"] / f"figure5_burst.{cfg['plotting']['format']}", dpi=int(cfg["plotting"]["dpi"]))
    plt.close(fig)


def make_all_plots(dirs: Dict[str, Path], cfg: Dict) -> None:
    plot_figure1(dirs, cfg)
    plot_figure2(dirs, cfg)
    plot_figure3(dirs, cfg)
    plot_figure3b(dirs, cfg)
    plot_figure4(dirs, cfg)
    plot_figure5(dirs, cfg)
