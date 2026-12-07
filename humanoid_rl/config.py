"""Hyperparameter configs. Field names match the config.json files saved with each run."""
import json
import os
from dataclasses import asdict, dataclass, fields


@dataclass
class BaseConfig:
    env_name: str = "Humanoid-v5"
    seed: int = 42
    max_training_timesteps: int = 1_000_000
    hidden_dim: int = 256
    gamma: float = 0.99
    print_freq: int = 10_000
    log_freq: int = 2_000
    save_model_freq: int = 50_000

    def save(self, run_dir):
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, run_dir):
        with open(os.path.join(run_dir, "config.json")) as f:
            data = json.load(f)
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class PPOConfig(BaseConfig):
    algo: str = "ppo"
    normalize_obs: bool = False
    normalize_rew: bool = False
    max_ep_len: int = 1000
    update_timestep: int = 4_000
    K_epochs: int = 20
    use_minibatch: bool = False
    minibatch_size: int = 64
    eps_clip: float = 0.2
    lam: float = 0.95
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    anneal_lr: bool = False
    max_grad_norm: float = 0.0
    ent_coef: float = 0.01
    learn_std: bool = False
    action_std: float = 0.2
    action_std_decay_rate: float = 0.002
    min_action_std: float = 0.05
    action_std_decay_freq: int = 20_000


@dataclass
class SACConfig(BaseConfig):
    algo: str = "sac"
    start_steps: int = 10_000
    batch_size: int = 256
    buffer_size: int = 1_000_000
    lr: float = 3e-4
    tau: float = 0.005
    update_every: int = 2  # one gradient update every 2 env steps


@dataclass
class DDPGConfig(BaseConfig):
    algo: str = "ddpg"
    normalize_obs: bool = False
    start_steps: int = 10_000
    update_after: int = 1_000
    update_every: int = 50
    batch_size: int = 256
    buffer_size: int = 1_000_000
    actor_lr: float = 1e-3
    critic_lr: float = 1e-3
    tau: float = 0.005
    max_grad_norm: float = 0.0
    expl_noise: float = 0.1
    noise_type: str = "gaussian"  # "gaussian", "ou" or "none"
    use_twin_critic: bool = False
    policy_delay: int = 1
    target_noise: float = 0.0
    noise_clip: float = 0.0


CONFIGS = {"ppo": PPOConfig, "sac": SACConfig, "ddpg": DDPGConfig}


def base_algo(variant):
    """'ppo_norm' -> 'ppo', 'ddpg_twin' -> 'ddpg', 'sac' -> 'sac'."""
    for prefix in CONFIGS:
        if variant.startswith(prefix):
            return prefix
    raise ValueError(f"Unknown variant: {variant}")
