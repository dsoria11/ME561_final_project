"""DDPG (Lillicrap et al., 2016) with optional TD3 features (Fujimoto et al., 2018), from scratch.

TD3 switches in DDPGConfig: use_twin_critic (clipped double-Q), policy_delay, target_noise/noise_clip.
"""
import copy
import os
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import RunningMeanStd, TrainLogger, get_run_dir, make_env, set_seed
from .config import DDPGConfig


class ReplayBuffer:
    """Circular buffer of (s, a, r, s', terminated). Sampling uses the agent's numpy Generator."""

    def __init__(self, obs_dim, act_dim, capacity, device):
        self.capacity, self.device = int(capacity), device
        self.obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((self.capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((self.capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((self.capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((self.capacity, 1), dtype=np.float32)
        self.ptr = self.size = 0

    def add(self, obs, act, rew, next_obs, done):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.done[i] = obs, act, rew, next_obs, done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        idx = rng.integers(low=0, high=self.size, size=batch_size)
        t = lambda x: torch.as_tensor(x[idx], dtype=torch.float32, device=self.device)
        return {"obs": t(self.obs), "act": t(self.act), "rew": t(self.rew),
                "next_obs": t(self.next_obs), "done": t(self.done)}


def mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity):
    layers = []
    for i in range(len(sizes) - 1):
        act = activation if i < len(sizes) - 2 else output_activation
        layers += [nn.Linear(sizes[i], sizes[i + 1]), act()]
    return nn.Sequential(*layers)


def init_output_layer(net, scale=3e-3):
    """Small uniform init of the last Linear layer (Lillicrap et al., 2016, Sec. 7)."""
    last = [m for m in net if isinstance(m, nn.Linear)][-1]
    nn.init.uniform_(last.weight, -scale, scale)
    nn.init.uniform_(last.bias, -scale, scale)


class Actor(nn.Module):
    """Deterministic policy: obs -> act_limit * tanh(f(obs))."""

    def __init__(self, obs_dim, act_dim, act_limit, hidden=(256, 256)):
        super().__init__()
        self.net = mlp([obs_dim, *hidden, act_dim], output_activation=nn.Tanh)
        init_output_layer(self.net)
        self.register_buffer("act_limit", torch.as_tensor(act_limit, dtype=torch.float32))

    def forward(self, obs):
        return self.net(obs) * self.act_limit


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 256)):
        super().__init__()
        self.net = mlp([obs_dim + act_dim, *hidden, 1])
        init_output_layer(self.net)

    def forward(self, obs, act):
        return self.net(torch.cat([obs, act], dim=-1))


class GaussianNoise:
    def __init__(self, act_dim, sigma, rng):
        self.sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float32), (act_dim,))
        self.act_dim, self.rng = act_dim, rng

    def reset(self):
        pass

    def __call__(self):
        return (self.sigma * self.rng.standard_normal(self.act_dim)).astype(np.float32)


class OUNoise:
    """Ornstein-Uhlenbeck noise, x_{t+1} = x_t + theta (mu - x_t) + sigma N(0, I); reset each episode."""

    def __init__(self, act_dim, sigma, rng, theta=0.15, mu=0.0):
        self.sigma = np.broadcast_to(np.asarray(sigma, dtype=np.float32), (act_dim,))
        self.act_dim, self.rng, self.theta, self.mu = act_dim, rng, theta, mu
        self.reset()

    def reset(self):
        self.x = np.zeros(self.act_dim, dtype=np.float32)

    def __call__(self):
        self.x = self.x + self.theta * (self.mu - self.x) + self.sigma * self.rng.standard_normal(self.act_dim)
        return self.x.astype(np.float32)


class NoNoise:
    def __init__(self, act_dim, *_):
        self.act_dim = act_dim

    def reset(self):
        pass

    def __call__(self):
        return np.zeros(self.act_dim, dtype=np.float32)


NOISES = {"gaussian": GaussianNoise, "ou": OUNoise, "none": NoNoise}


class DDPGAgent:
    def __init__(self, obs_dim, act_dim, act_limit, cfg: DDPGConfig, device="cpu"):
        self.cfg, self.device = cfg, torch.device(device)
        self.act_limit = np.broadcast_to(np.asarray(act_limit, dtype=np.float32), (act_dim,)).copy()
        self.rng = np.random.default_rng(cfg.seed)
        hidden = (cfg.hidden_dim, cfg.hidden_dim)

        self.actor = Actor(obs_dim, act_dim, self.act_limit, hidden).to(self.device)
        self.critic = Critic(obs_dim, act_dim, hidden).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_params = list(self.critic.parameters())
        targets = [self.actor_target, self.critic_target]
        if cfg.use_twin_critic:
            self.critic2 = Critic(obs_dim, act_dim, hidden).to(self.device)
            self.critic2_target = copy.deepcopy(self.critic2)
            self.critic_params += list(self.critic2.parameters())
            targets.append(self.critic2_target)
        for net in targets:
            for p in net.parameters():
                p.requires_grad_(False)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic_params, lr=cfg.critic_lr)
        self.buffer = ReplayBuffer(obs_dim, act_dim, cfg.buffer_size, self.device)
        self.noise = NOISES[cfg.noise_type](act_dim, cfg.expl_noise * self.act_limit, self.rng)
        self.n_updates = 0

    @torch.no_grad()
    def act(self, obs, noise=True):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action = self.actor(obs_t).squeeze(0).cpu().numpy()
        if noise:
            action += self.noise()
        return np.clip(action, -self.act_limit, self.act_limit)

    def critic_loss(self, b):
        with torch.no_grad():
            next_act = self.actor_target(b["next_obs"])
            if self.cfg.target_noise > 0.0:  # TD3 target policy smoothing
                lim = self.actor.act_limit
                eps = (torch.randn_like(next_act) * self.cfg.target_noise * lim).clamp(
                    -self.cfg.noise_clip * lim, self.cfg.noise_clip * lim)
                next_act = (next_act + eps).clamp(-lim, lim)
            q_next = self.critic_target(b["next_obs"], next_act)
            if self.cfg.use_twin_critic:  # TD3 clipped double-Q
                q_next = torch.min(q_next, self.critic2_target(b["next_obs"], next_act))
            y = b["rew"] + self.cfg.gamma * (1.0 - b["done"]) * q_next
        loss = F.mse_loss(self.critic(b["obs"], b["act"]), y)
        if self.cfg.use_twin_critic:
            loss = loss + F.mse_loss(self.critic2(b["obs"], b["act"]), y)
        return loss

    @staticmethod
    def soft_update(net, target, tau):
        for p, p_t in zip(net.parameters(), target.parameters()):
            p_t.data.copy_(tau * p.data + (1.0 - tau) * p_t.data)

    def update(self, batch):
        loss = self.critic_loss(batch)
        self.critic_opt.zero_grad(set_to_none=True)
        loss.backward()
        if self.cfg.max_grad_norm > 0.0:
            nn.utils.clip_grad_norm_(self.critic_params, self.cfg.max_grad_norm)
        self.critic_opt.step()
        self.n_updates += 1

        if self.n_updates % self.cfg.policy_delay == 0:
            for p in self.critic_params:
                p.requires_grad_(False)
            actor_loss = -self.critic(batch["obs"], self.actor(batch["obs"])).mean()
            self.actor_opt.zero_grad(set_to_none=True)
            actor_loss.backward()
            if self.cfg.max_grad_norm > 0.0:
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)
            self.actor_opt.step()
            for p in self.critic_params:
                p.requires_grad_(True)

            self.soft_update(self.actor, self.actor_target, self.cfg.tau)
            self.soft_update(self.critic, self.critic_target, self.cfg.tau)
            if self.cfg.use_twin_critic:
                self.soft_update(self.critic2, self.critic2_target, self.cfg.tau)

    def save(self, path):
        state = {"cfg": asdict(self.cfg), "act_limit": self.act_limit,
                 "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                 "actor_target": self.actor_target.state_dict(),
                 "critic_target": self.critic_target.state_dict(), "n_updates": self.n_updates}
        if self.cfg.use_twin_critic:
            state["critic2"] = self.critic2.state_dict()
            state["critic2_target"] = self.critic2_target.state_dict()
        torch.save(state, path)

    def load(self, path):
        state = torch.load(path, map_location=self.device, weights_only=False)
        for name in ("actor", "critic", "actor_target", "critic_target"):
            getattr(self, name).load_state_dict(state[name])
        if self.cfg.use_twin_critic and "critic2" in state:
            self.critic2.load_state_dict(state["critic2"])
            self.critic2_target.load_state_dict(state["critic2_target"])
        self.n_updates = state.get("n_updates", 0)
        return self


def train_ddpg(cfg: DDPGConfig, out_dir="runs", device="cpu"):
    set_seed(cfg.seed)
    run_dir = get_run_dir(out_dir, cfg.algo, cfg.seed)
    cfg.save(run_dir)
    ckpt, rms_path = os.path.join(run_dir, "ddpg_model.pth"), os.path.join(run_dir, "obs_rms.npz")

    env = make_env(seed=cfg.seed)
    obs_dim = env.observation_space.shape[0]
    obs_rms = RunningMeanStd((obs_dim,)) if cfg.normalize_obs else None
    agent = DDPGAgent(obs_dim, env.action_space.shape[0], float(env.action_space.high[0]), cfg, device)
    log = TrainLogger(os.path.join(run_dir, "ddpg_log.csv"), cfg)
    norm = (lambda s: obs_rms.normalize(s)) if obs_rms is not None else (lambda s: s)

    def save():
        agent.save(ckpt)
        if obs_rms is not None:
            obs_rms.save(rms_path)

    state, _ = env.reset(seed=cfg.seed)
    state = norm(state)
    agent.noise.reset()
    ep_return = 0.0
    for time_step in range(1, cfg.max_training_timesteps + 1):
        if time_step <= cfg.start_steps:
            action = env.action_space.sample()
        else:
            action = agent.act(state, noise=True)
        next_state, reward, terminated, truncated, _ = env.step(action)
        # Note: observations are normalized with the running stats at the time they are stored.
        next_state = norm(next_state)
        agent.buffer.add(state, action, reward, next_state, float(terminated))
        state = next_state
        ep_return += reward

        if time_step >= cfg.update_after and time_step % cfg.update_every == 0:
            for _ in range(cfg.update_every):
                agent.update(agent.buffer.sample(cfg.batch_size, agent.rng))
        if terminated or truncated:
            log.episode_end(ep_return)
            state, _ = env.reset()
            state = norm(state)
            agent.noise.reset()
            ep_return = 0.0
        log.step(time_step)
        if time_step % cfg.save_model_freq == 0:
            save()

    save()
    log.close()
    env.close()
