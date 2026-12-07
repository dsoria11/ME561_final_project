"""Load trained policies, evaluate them deterministically, and compute gait metrics.

    python -m humanoid_rl.evaluate --runs runs --results results
"""
import argparse
import os

import numpy as np
import pandas as pd

from .common import RunningMeanStd, get_device, get_run_dir, make_env
from .config import CONFIGS, base_algo
from .experiments import EXPERIMENTS


def load_policy(variant, seed, runs_dir="runs", device="cpu"):
    """Return a deterministic policy obs -> action for a trained run."""
    from .ddpg import DDPGAgent
    from .ppo import PPO
    from .sac import SACAgent

    run_dir = get_run_dir(runs_dir, variant, seed)
    algo = base_algo(variant)
    cfg = CONFIGS[algo].load(run_dir)
    ckpt = os.path.join(run_dir, f"{algo}_model.pth")

    env = make_env()
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]
    act_limit = float(env.action_space.high[0])
    env.close()

    obs_rms = None
    rms_path = os.path.join(run_dir, "obs_rms.npz")
    if getattr(cfg, "normalize_obs", False):
        obs_rms = RunningMeanStd((obs_dim,))
        obs_rms.load(rms_path)

    if algo == "ppo":
        agent = PPO(obs_dim, act_dim, cfg, device)
        agent.load(ckpt)
        raw = agent.act_deterministic
    elif algo == "sac":
        agent = SACAgent(obs_dim, act_dim, act_limit, cfg, device)
        agent.load(ckpt)
        raw = lambda o: agent.select_action(o, deterministic=True)
    else:
        agent = DDPGAgent(obs_dim, act_dim, act_limit, cfg, device).load(ckpt)
        raw = lambda o: agent.act(o, noise=False)

    if obs_rms is None:
        return raw
    return lambda o: raw(obs_rms.normalize(o, update=False))


def rollout(policy, n_episodes=10, seed_offset=10_000):
    """Run deterministic episodes on held-out env seeds. Returns one dict per episode with
    return, length, distance, speed and the five gait metrics from Sec. 3.5 of the report."""
    env = make_env()
    dt = env.unwrapped.dt  # 0.015 s
    out = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed_offset + ep)
        data = env.unwrapped.data
        x0, y0 = data.qpos[0], data.qpos[1]
        ep_ret, length, done = 0.0, 0, False
        drift, tilt, jerk, r_leg, l_leg = [], [], [], [], []
        sq_torque, prev = 0.0, None
        while not done:
            action = policy(obs)
            obs, r, terminated, truncated, _ = env.step(action)
            ep_ret += r
            length += 1
            done = terminated or truncated
            q = data.qpos
            drift.append(abs(q[1] - y0))
            _, qx, qy, _ = q[3:7]  # root quaternion (w, x, y, z)
            tilt.append(np.degrees(np.arccos(np.clip(1.0 - 2.0 * (qx**2 + qy**2), -1.0, 1.0))))
            if prev is not None:
                jerk.append(np.linalg.norm(action - prev))
            prev = np.array(action, copy=True)
            sq_torque += float(np.sum(action**2))
            r_leg.append(q[10:14].copy())  # right hip x/z/y + knee
            l_leg.append(q[14:18].copy())  # left hip x/z/y + knee
        dist = data.qpos[0] - x0
        r_rom, l_rom = np.mean(np.std(r_leg, axis=0)), np.mean(np.std(l_leg, axis=0))
        out.append({
            "return": ep_ret, "length": length, "distance": dist, "speed": dist / (length * dt),
            "max_drift": max(drift), "tilt_std": np.std(tilt),
            "jerk": np.mean(jerk) if jerk else np.nan,
            "effort_per_m": sq_torque / dist if dist >= 0.5 else np.nan,  # masked per episode
            "symmetry": 100.0 * (1.0 - abs(r_rom - l_rom) / (r_rom + l_rom + 1e-8)),
        })
    env.close()
    return out


METRICS = ["return", "length", "distance", "speed", "max_drift", "tilt_std", "jerk", "effort_per_m", "symmetry"]


def evaluate_all(runs_dir="runs", variants=None, n_episodes=10, device="cpu"):
    """Per-seed means over episodes (one row per variant x seed)."""
    rows = []
    for variant in variants or EXPERIMENTS:
        for seed in EXPERIMENTS[variant][2]:
            ckpt = os.path.join(runs_dir, f"{variant}_seed_{seed}", f"{base_algo(variant)}_model.pth")
            if not os.path.exists(ckpt):
                continue
            eps = pd.DataFrame(rollout(load_policy(variant, seed, runs_dir, device), n_episodes))
            rows.append({"variant": variant, "seed": seed, **eps[METRICS].mean().to_dict()})
            print(f"{variant:18s} seed {seed:2d}  return {rows[-1]['return']:8.1f}", flush=True)
    return pd.DataFrame(rows)


def summarize(per_seed):
    """Mean +/- std across seeds, sorted by return (Tables 2 and 3 of the report)."""
    g = per_seed.groupby("variant")[METRICS].agg(["mean", "std"])
    g = g.sort_values(("return", "mean"), ascending=False)

    def pm(col, d=2):
        return [("—" if pd.isna(m) else f"{m:.{d}f}" if pd.isna(s) else f"{m:.{d}f} ± {s:.{d}f}")
                for m, s in zip(g[(col, "mean")], g[(col, "std")])]

    main = pd.DataFrame({"Algorithm": g.index, "Return": pm("return"), "Episode Length": pm("length"),
                         "Distance (m)": pm("distance"), "Speed (m/s)": pm("speed")})
    gait = pd.DataFrame({"Algorithm": g.index, "Max Drift (m)": pm("max_drift"),
                         "Tilt Wobble (deg)": pm("tilt_std", 1), "Action Jerk": pm("jerk"),
                         "Effort / m": pm("effort_per_m", 1), "Leg Symmetry (%)": pm("symmetry", 1)})
    return main, gait


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", default="runs")
    p.add_argument("--results", default="results")
    p.add_argument("--variants", nargs="*", choices=list(EXPERIMENTS))
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()

    os.makedirs(a.results, exist_ok=True)
    per_seed = evaluate_all(a.runs, a.variants, a.episodes, get_device(a.device))
    per_seed.to_csv(os.path.join(a.results, "eval_per_seed.csv"), index=False)
    main_tbl, gait_tbl = summarize(per_seed)
    main_tbl.to_csv(os.path.join(a.results, "eval_summary.csv"), index=False)
    gait_tbl.to_csv(os.path.join(a.results, "gait_metrics.csv"), index=False)
    print("\n" + main_tbl.to_string(index=False) + "\n\n" + gait_tbl.to_string(index=False))


if __name__ == "__main__":
    main()
