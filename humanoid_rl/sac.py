"""Soft Actor-Critic with twin critics and automatic temperature tuning, implemented from scratch."""
import copy
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Normal

from .common import TrainLogger, get_run_dir, make_env, set_seed
from .config import SACConfig


def mlp_relu(in_dim, out_dim, hidden):
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity, device):
        self.capacity, self.device = capacity, device
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.ptr = self.size = 0

    def add(self, obs, act, rew, next_obs, done):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.done[i] = obs, act, rew, next_obs, done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return tuple(torch.as_tensor(x[idx], dtype=torch.float32, device=self.device)
                     for x in (self.obs, self.act, self.rew, self.next_obs, self.done))


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim, act_dim, act_limit=0.4, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.mean_layer = nn.Linear(hidden, act_dim)
        self.log_std_layer = nn.Linear(hidden, act_dim)
        self.act_limit = act_limit

    def forward(self, obs, deterministic=False):
        h = self.net(obs)
        mean = self.mean_layer(h)
        std = torch.clamp(self.log_std_layer(h), -20.0, 2.0).exp()
        dist = Normal(mean, std)
        u = mean if deterministic else dist.rsample()
        squashed = torch.tanh(u)
        # log-density of a = act_limit * tanh(u): change of variables (Eq. 6 in the report)
        log_prob = dist.log_prob(u) - torch.log(self.act_limit * (1.0 - squashed.pow(2)) + 1e-6)
        return squashed * self.act_limit, log_prob.sum(dim=-1, keepdim=True)


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.q1 = mlp_relu(obs_dim + act_dim, 1, hidden)
        self.q2 = mlp_relu(obs_dim + act_dim, 1, hidden)

    def forward(self, obs, act):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


class SACAgent:
    def __init__(self, obs_dim, act_dim, act_limit, cfg: SACConfig, device="cpu"):
        self.cfg, self.device = cfg, device
        self.buffer = ReplayBuffer(obs_dim, act_dim, cfg.buffer_size, device)
        self.actor = SquashedGaussianActor(obs_dim, act_dim, act_limit, cfg.hidden_dim).to(device)
        self.critic = TwinQCritic(obs_dim, act_dim, cfg.hidden_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.target_entropy = -float(act_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_opt = optim.Adam([self.log_alpha], lr=cfg.lr)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def select_action(self, obs, deterministic=False):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.actor(obs_t, deterministic=deterministic)[0].squeeze(0).cpu().numpy()

    def update(self):
        obs, act, rew, next_obs, done = self.buffer.sample(self.cfg.batch_size)

        with torch.no_grad():
            next_act, next_logp = self.actor(next_obs)
            q1_t, q2_t = self.critic_target(next_obs, next_act)
            target_q = rew + self.cfg.gamma * (1.0 - done) * (torch.min(q1_t, q2_t) - self.alpha * next_logp)
        q1, q2 = self.critic(obs, act)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        for p in self.critic.parameters():
            p.requires_grad_(False)
        new_act, logp = self.actor(obs)
        actor_loss = (self.alpha.detach() * logp - torch.min(*self.critic(obs, new_act))).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        for p in self.critic.parameters():
            p.requires_grad_(True)

        alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        with torch.no_grad():
            for p, p_t in zip(self.critic.parameters(), self.critic_target.parameters()):
                p_t.mul_(1.0 - self.cfg.tau).add_(self.cfg.tau * p)

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
                    "critic_target": self.critic_target.state_dict(),
                    "log_alpha": self.log_alpha.detach().cpu()}, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.critic_target.load_state_dict(ckpt["critic_target"])
        self.log_alpha.data.copy_(ckpt["log_alpha"].to(self.device))


def train_sac(cfg: SACConfig, out_dir="runs", device="cpu"):
    set_seed(cfg.seed)
    run_dir = get_run_dir(out_dir, cfg.algo, cfg.seed)
    cfg.save(run_dir)
    ckpt = os.path.join(run_dir, "sac_model.pth")

    env = make_env(seed=cfg.seed)
    agent = SACAgent(env.observation_space.shape[0], env.action_space.shape[0],
                     float(env.action_space.high[0]), cfg, device)
    log = TrainLogger(os.path.join(run_dir, "sac_log.csv"), cfg,
                      extra=lambda: f" | alpha {agent.alpha.item():.3f}")

    state, _ = env.reset(seed=cfg.seed)
    ep_return = 0.0
    for time_step in range(1, cfg.max_training_timesteps + 1):
        if time_step <= cfg.start_steps:
            action = env.action_space.sample()
        else:
            action = agent.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        # store `terminated` only, so time-limit truncation still bootstraps
        agent.buffer.add(state, action, reward, next_state, float(terminated))
        state = next_state
        ep_return += reward

        if time_step >= cfg.start_steps and time_step % cfg.update_every == 0:
            agent.update()
        if terminated or truncated:
            log.episode_end(ep_return)
            state, _ = env.reset()
            ep_return = 0.0
        log.step(time_step)
        if time_step % cfg.save_model_freq == 0:
            agent.save(ckpt)

    agent.save(ckpt)
    log.close()
    env.close()
