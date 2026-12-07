"""Shared utilities: seeding, devices, environments, observation normalization, logging."""
import os
import random
from datetime import datetime

import gymnasium as gym
import numpy as np
import torch

ENV_ID = "Humanoid-v5"


def get_device(name=None):
    if name:
        return torch.device(name)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_run_dir(out_dir, variant, seed):
    run_dir = os.path.join(out_dir, f"{variant}_seed_{seed}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def make_env(seed=None, **kwargs):
    env = gym.make(ENV_ID, **kwargs)
    if seed is not None:
        env.reset(seed=seed)
    return env


class RunningMeanStd:
    """Running mean/variance (parallel-batch form of Welford's algorithm)."""

    def __init__(self, shape, eps=1e-4):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = eps

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        batch_mean, batch_var, batch_count = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / tot
        self.mean = self.mean + delta * batch_count / tot
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x, update=True, clip=10.0):
        if update:
            self.update(x)
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip).astype(np.float32)

    def save(self, path):
        np.savez(path, mean=self.mean, var=self.var, count=self.count)

    def load(self, path):
        data = np.load(path)
        self.mean, self.var, self.count = data["mean"], data["var"], float(data["count"])


class TrainLogger:
    """Writes average episode return to <run_dir>/<algo>_log.csv every `log_freq` steps
    and prints progress every `print_freq` steps."""

    def __init__(self, path, cfg, extra=lambda: ""):
        self.cfg, self.extra = cfg, extra
        self.f = open(path, "w")
        self.f.write("episode,timestep,reward\n")
        self.episodes = 0
        self._log = [0.0, 0]
        self._print = [0.0, 0]
        self.start = datetime.now().replace(microsecond=0)
        print(f"Starting {cfg.algo} (seed {cfg.seed}) at {self.start}", flush=True)

    def episode_end(self, ep_return):
        self.episodes += 1
        for acc in (self._log, self._print):
            acc[0] += ep_return
            acc[1] += 1

    def step(self, t):
        if t % self.cfg.log_freq == 0 and self._log[1] > 0:
            self.f.write(f"{self.episodes},{t},{round(self._log[0] / self._log[1], 4)}\n")
            self.f.flush()
            self._log = [0.0, 0]
        if t % self.cfg.print_freq == 0 and self._print[1] > 0:
            avg = round(self._print[0] / self._print[1], 2)
            print(f"[{self.cfg.algo} s{self.cfg.seed}] Ep {self.episodes} | Step {t} | "
                  f"Avg return {avg}{self.extra()}", flush=True)
            self._print = [0.0, 0]

    def elapsed(self):
        return datetime.now().replace(microsecond=0) - self.start

    def close(self):
        self.f.close()
        print(f"Finished {self.cfg.algo} (seed {self.cfg.seed}) in {self.elapsed()}", flush=True)
