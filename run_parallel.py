"""Run training jobs in parallel on a multi-core CPU.

Each job writes its config, CSV log, checkpoint and a stdout log to ./runs/<algo>_seed_<seed>/
Copy the ./runs folder into Drive (me561/Humanoid-v5) afterwards to evaluate/plot in Colab.
"""
import os
os.environ["OMP_NUM_THREADS"] = "1"   # one core per job, otherwise jobs fight over threads
os.environ["MKL_NUM_THREADS"] = "1"

import contextlib
import multiprocessing as mp

TEST_MODE = False

N_WORKERS = 7          # Current PC has 8 cores: leave one free for the OS
SEEDS = [0] if TEST_MODE else [0, 1, 42]

# ---------------------------------------------------------------- job list
# (algo_family, config kwargs). Edit freely; already-finished runs can be removed.
PPO_NORM = dict(normalize_obs=True, normalize_rew=True, max_grad_norm=0.5)
PPO_FULL = dict(**PPO_NORM, use_minibatch=True, minibatch_size=64, K_epochs=10,
                lr_actor=3e-4, lr_critic=3e-4, anneal_lr=True, learn_std=True, ent_coef=0.0)
DDPG_STABLE = dict(normalize_obs=True, max_grad_norm=1.0, actor_lr=1e-4, critic_lr=3e-4,
                   start_steps=10_000, update_after=10_000, update_every=1, expl_noise=0.15)
TD3 = dict(DDPG_STABLE, actor_lr=3e-4, use_twin_critic=True, policy_delay=2,
           target_noise=0.2, noise_clip=0.5)

JOBS = []
for s in SEEDS:
    JOBS += [
        ("ddpg", dict(algo="ddpg_twin",        seed=s, **TD3)),
        ("ddpg", dict(algo="ddpg_stable",      seed=s, **DDPG_STABLE)),
        ("ddpg", dict(algo="ddpg_twin_no_cdq", seed=s, **dict(TD3, use_twin_critic=False))),
    ]
for s in SEEDS:
    JOBS += [
        ("ppo",  dict(algo="ppo_obsnorm", seed=s, normalize_obs=True)),
        ("ppo",  dict(algo="ppo_norm",    seed=s, **PPO_NORM)),
        ("ppo",  dict(algo="ppo_mb",      seed=s, **PPO_FULL)),
    ]


def run(job):
    family, kwargs = job
    import torch
    import me561_rl as m

    torch.set_num_threads(1)
    m.device = torch.device("cpu")
    m.BASE_DIR = os.path.abspath("runs_test" if TEST_MODE else "runs")

    if TEST_MODE:
        kwargs = {**kwargs, "max_training_timesteps": 20_000, "save_model_freq": 10_000}

    cfg = {"ppo": m.PPOConfig, "sac": m.SACConfig, "ddpg": m.DDPGConfig}[family](**kwargs)
    train = {"ppo": m.train_ppo, "sac": m.train_sac, "ddpg": m.train_ddpg}[family]

    run_dir = m.get_run_dir(cfg.algo, cfg.seed)
    with open(os.path.join(run_dir, "stdout.txt"), "w") as f, contextlib.redirect_stdout(f):
        train(cfg)
    return f"done: {cfg.algo} seed {cfg.seed}"

if __name__ == "__main__":
    print(f"{len(JOBS)} jobs on {N_WORKERS} workers")
    with mp.Pool(N_WORKERS, maxtasksperchild=1) as pool:
        for msg in pool.imap_unordered(run, JOBS):
            print(msg, flush=True)
