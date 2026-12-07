"""The 10 configurations reported in the paper (Table 2), with their exact settings."""
from .config import DDPGConfig, PPOConfig, SACConfig

SEEDS = [0, 1, 42]

_PPO_NORM = dict(normalize_obs=True, normalize_rew=True, max_grad_norm=0.5)
_PPO_MB = dict(**_PPO_NORM, use_minibatch=True, minibatch_size=64, K_epochs=10,
               lr_actor=3e-4, lr_critic=3e-4, anneal_lr=True, learn_std=True, ent_coef=0.0)
_DDPG_STABLE = dict(normalize_obs=True, max_grad_norm=1.0, actor_lr=1e-4, critic_lr=3e-4,
                    start_steps=10_000, update_after=10_000, update_every=1, expl_noise=0.15)
_TD3 = dict(_DDPG_STABLE, actor_lr=3e-4, use_twin_critic=True, policy_delay=2,
            target_noise=0.2, noise_clip=0.5)

# variant name -> (config class, overrides, seeds)
EXPERIMENTS = {
    # Baselines
    "ppo":              (PPOConfig,  {},                                    SEEDS),
    "sac":              (SACConfig,  {},                                    SEEDS),
    "ddpg":             (DDPGConfig, {},                                    SEEDS),
    # PPO ladder
    "ppo_obsnorm":      (PPOConfig,  dict(normalize_obs=True),              SEEDS),
    "ppo_norm":         (PPOConfig,  _PPO_NORM,                             SEEDS),
    "ppo_mb":           (PPOConfig,  _PPO_MB,                               SEEDS),
    "ppo_mb_3m":        (PPOConfig,  dict(_PPO_MB, max_training_timesteps=3_000_000), [42]),
    # DDPG -> TD3 ladder
    "ddpg_stable":      (DDPGConfig, _DDPG_STABLE,                          SEEDS),
    "ddpg_twin":        (DDPGConfig, _TD3,                                  SEEDS),
    "ddpg_twin_no_cdq": (DDPGConfig, dict(_TD3, use_twin_critic=False),     SEEDS),
}


def make_config(variant, seed, **overrides):
    cls, base, _ = EXPERIMENTS[variant]
    return cls(algo=variant, seed=seed, **{**base, **overrides})
