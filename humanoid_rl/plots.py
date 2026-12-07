"""Make the report figures from training logs and evaluation results.

    python -m humanoid_rl.plots --runs runs --results results
"""
import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import base_algo
from .experiments import EXPERIMENTS

BASELINES = {"sac": "#1f77b4", "ppo": "#ff7f0e", "ddpg": "#2ca02c"}
PPO_LADDER = [("ppo", "Baseline"), ("ppo_obsnorm", "+Obs norm"), ("ppo_norm", "+Rew norm,\nclip"),
              ("ppo_mb", "+MB, σ, LR"), ("ppo_mb_3m", "+MB (3M)"), ("sac", "SAC (ref)")]
DDPG_LADDER = [("ddpg", "Baseline"), ("ddpg_stable", "Stable"), ("ddpg_twin", "TD3"),
               ("ddpg_twin_no_cdq", "TD3 − twin Q"), ("sac", "SAC (ref)")]


def load_curves(runs_dir, variant, grid, smooth=10):
    """Smoothed per-seed curves interpolated onto a common timestep grid."""
    curves = []
    for seed in EXPERIMENTS[variant][2]:
        f = os.path.join(runs_dir, f"{variant}_seed_{seed}", f"{base_algo(variant)}_log.csv")
        if os.path.exists(f):
            df = pd.read_csv(f)
            r = df["reward"].rolling(smooth, min_periods=1).mean()
            curves.append(np.interp(grid, df["timestep"], r, right=np.nan))
    return np.array(curves)


def plot_curves(runs_dir, variants, colors, title, path, max_steps=1_000_000):
    grid = np.linspace(0, max_steps, 500)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plotted = False
    for i, v in enumerate(variants):
        c = load_curves(runs_dir, v, grid)
        if len(c) == 0:
            continue
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # grid points past the end of a log are NaN
            mean, std = np.nanmean(c, axis=0), np.nanstd(c, axis=0)
        plotted = True
        color = colors.get(v, plt.cm.tab10(i % 10))
        ax.plot(grid, mean, label=f"{v} (n={len(c)})", color=color, linewidth=1.8)
        ax.fill_between(grid, mean - std, mean + std, alpha=0.2, color=color)
    ax.set(xlim=(0, max_steps), xlabel="Environment steps", ylabel="Average episode return", title=title)
    if plotted:
        ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=200)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def plot_ablation_bar(per_seed, ladder, title, path, bar_color="#ba0c2f", sac_color="#007a86"):
    stats = per_seed.groupby("variant")["return"].agg(["mean", "std"]).fillna(0.0)
    ladder = [(k, lab) for k, lab in ladder if k in stats.index]
    if not ladder:
        return
    means = [stats.loc[k, "mean"] for k, _ in ladder]
    stds = [stats.loc[k, "std"] for k, _ in ladder]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(ladder))
    bars = ax.bar(x, means, yerr=stds, capsize=5, width=0.58, edgecolor="black", linewidth=0.8,
                  color=[sac_color if k == "sac" else bar_color for k, _ in ladder])
    if "sac" in stats.index:
        ax.axhline(stats.loc["sac", "mean"], color=sac_color, linestyle="--", linewidth=1.2, alpha=0.6)
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + s + 120, f"{m:.0f}", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_xticks(x, [lab for _, lab in ladder])
    ax.set_ylabel("Eval return (mean ± std over seeds)")
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(0, max(6200, max(m + s for m, s in zip(means, stds)) + 600))
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path + ".png", dpi=300)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results")
    a = p.parse_args()
    fig_dir = os.path.join(a.results, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    plot_curves(a.runs, list(BASELINES), BASELINES, "Humanoid-v5 baselines (mean ± std over 3 seeds)",
                os.path.join(fig_dir, "baseline_learning_curves"))
    plot_curves(a.runs, list(EXPERIMENTS), BASELINES, "All 10 configurations (first 1M steps)",
                os.path.join(fig_dir, "all_learning_curves"))
    plot_curves(a.runs, ["ppo_mb_3m"], {}, "ppo_mb_3m (seed 42, 3M steps)",
                os.path.join(fig_dir, "ppo_mb_3m_learning_curve"), max_steps=3_000_000)

    per_seed_csv = os.path.join(a.results, "eval_per_seed.csv")
    if os.path.exists(per_seed_csv):
        per_seed = pd.read_csv(per_seed_csv)
        plot_ablation_bar(per_seed, PPO_LADDER, "PPO ablation: final evaluation return",
                          os.path.join(fig_dir, "ppo_ablation_bar"))
        plot_ablation_bar(per_seed, DDPG_LADDER, "DDPG → TD3: final evaluation return",
                          os.path.join(fig_dir, "ddpg_ablation_bar"))
    else:
        print(f"{per_seed_csv} not found: run `python -m humanoid_rl.evaluate` first for the bar charts")
    print(f"Figures saved to {fig_dir}")


if __name__ == "__main__":
    main()
