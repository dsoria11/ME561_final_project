"""Train one or more configurations, optionally in parallel (one CPU core per run).

Examples:
    python -m humanoid_rl.train --variants sac --seeds 0              # one run
    python -m humanoid_rl.train --variants ppo ppo_norm               # all seeds of two variants
    python -m humanoid_rl.train --all --workers 7                     # everything in the report
    python -m humanoid_rl.train --variants sac --seeds 0 --steps 20000  # quick smoke test
"""
import argparse
import os
import multiprocessing as mp

from .experiments import EXPERIMENTS, make_config


def run_job(job):
    variant, seed, overrides, out_dir, device, threads = job
    import torch
    from .common import get_device
    from .config import base_algo
    from .ddpg import train_ddpg
    from .ppo import train_ppo
    from .sac import train_sac

    torch.set_num_threads(threads)
    cfg = make_config(variant, seed, **overrides)
    train = {"ppo": train_ppo, "sac": train_sac, "ddpg": train_ddpg}[base_algo(variant)]
    train(cfg, out_dir=out_dir, device=get_device(device))
    return f"done: {variant} seed {seed}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", nargs="*", choices=list(EXPERIMENTS), default=[])
    p.add_argument("--all", action="store_true", help="train every variant in experiments.py")
    p.add_argument("--seeds", nargs="*", type=int, help="override the default seeds")
    p.add_argument("--steps", type=int, help="override max_training_timesteps (e.g. for a quick test)")
    p.add_argument("--out", default="runs", help="output directory for logs and checkpoints")
    p.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    p.add_argument("--workers", type=int, default=1, help="parallel runs (use CPU device when > 1)")
    a = p.parse_args()

    variants = list(EXPERIMENTS) if a.all else a.variants
    if not variants:
        p.error("pass --variants ... or --all")
    overrides = {"max_training_timesteps": a.steps} if a.steps else {}
    if a.steps:
        overrides.update(save_model_freq=min(50_000, a.steps), print_freq=min(10_000, a.steps))
    threads = 1 if a.workers > 1 else max(1, os.cpu_count() // 2)
    device = a.device or ("cpu" if a.workers > 1 else None)
    jobs = [(v, s, overrides, a.out, device, threads)
            for v in variants for s in (a.seeds or EXPERIMENTS[v][2])]
    print(f"{len(jobs)} run(s), {a.workers} worker(s)")

    if a.workers == 1:
        for job in jobs:
            print(run_job(job))
    else:
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
            for msg in pool.imap_unordered(run_job, jobs):
                print(msg, flush=True)


if __name__ == "__main__":
    main()
