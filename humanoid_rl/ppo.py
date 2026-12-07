"""Proximal Policy Optimization (clipped surrogate + GAE), implemented from scratch."""
import os

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import MultivariateNormal, Normal

from .common import RunningMeanStd, TrainLogger, get_run_dir, make_env, set_seed
from .config import PPOConfig

ACT_SCALE = 0.4  # Humanoid-v5 action bound


def mlp_tanh(in_dim, out_dim, hidden):
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, out_dim),
    )


class RolloutBuffer:
    def __init__(self):
        self.clear()

    def clear(self):
        self.states, self.actions, self.logprobs = [], [], []
        self.rewards, self.state_values, self.is_terminals = [], [], []


class ActorCritic(nn.Module):
    """Gaussian policy with mean 0.4*tanh(f(s)) and either a fixed (scheduled) or learned std."""

    def __init__(self, state_dim, action_dim, action_std_init, hidden=256, learn_std=False, device="cpu"):
        super().__init__()
        self.action_dim, self.learn_std, self.device = action_dim, learn_std, device
        if learn_std:
            self.log_std = nn.Parameter(torch.full((action_dim,), float(np.log(action_std_init))))
        else:
            self.action_var = torch.full((action_dim,), action_std_init**2).to(device)
        self.actor = nn.Sequential(*mlp_tanh(state_dim, action_dim, hidden), nn.Tanh())
        self.critic = mlp_tanh(state_dim, 1, hidden)

    def set_action_std(self, std):
        if not self.learn_std:
            self.action_var = torch.full((self.action_dim,), std * std).to(self.device)

    def _dist(self, mean):
        if self.learn_std:
            return Normal(mean, self.log_std.clamp(-5.0, 0.5).exp().expand_as(mean))
        if mean.dim() == 1:
            return MultivariateNormal(mean, torch.diag(self.action_var).unsqueeze(0))
        return MultivariateNormal(mean, torch.diag_embed(self.action_var.expand_as(mean)))

    def _logp(self, dist, action):
        lp = dist.log_prob(action)
        return lp.sum(-1) if self.learn_std else lp

    def act(self, state):
        dist = self._dist(self.actor(state) * ACT_SCALE)
        action = dist.sample()
        return action.detach(), self._logp(dist, action).detach(), self.critic(state).detach()

    def evaluate(self, state, action):
        dist = self._dist(self.actor(state) * ACT_SCALE)
        entropy = dist.entropy().sum(-1) if self.learn_std else dist.entropy()
        return self._logp(dist, action), self.critic(state), entropy


class PPO:
    def __init__(self, state_dim, action_dim, cfg: PPOConfig, device="cpu"):
        self.cfg, self.device = cfg, device
        self.action_std = cfg.action_std
        self.buffer = RolloutBuffer()

        self.policy = ActorCritic(state_dim, action_dim, cfg.action_std, cfg.hidden_dim,
                                  cfg.learn_std, device).to(device)
        actor_params = list(self.policy.actor.parameters())
        if cfg.learn_std:
            actor_params.append(self.policy.log_std)
        self.optimizer = torch.optim.Adam([
            {"params": actor_params, "lr": cfg.lr_actor},
            {"params": self.policy.critic.parameters(), "lr": cfg.lr_critic},
        ])
        self.policy_old = ActorCritic(state_dim, action_dim, cfg.action_std, cfg.hidden_dim,
                                      cfg.learn_std, device).to(device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.mse = nn.MSELoss()

    def decay_action_std(self):
        if not self.cfg.learn_std:
            self.action_std = max(self.cfg.min_action_std,
                                  round(self.action_std - self.cfg.action_std_decay_rate, 4))
            self.policy.set_action_std(self.action_std)
            self.policy_old.set_action_std(self.action_std)

    def select_action(self, state):
        with torch.no_grad():
            state = torch.FloatTensor(state).to(self.device)
            action, logprob, value = self.policy_old.act(state)
        b = self.buffer
        b.states.append(state); b.actions.append(action)
        b.logprobs.append(logprob); b.state_values.append(value)
        return action.cpu().numpy().flatten()

    @torch.no_grad()
    def act_deterministic(self, state):
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        return (self.policy_old.actor(s) * ACT_SCALE).cpu().numpy()

    @staticmethod
    def compute_gae(rews, vals, dones, gamma, lam):
        # Note: the last step of each rollout bootstraps with V = 0 (see README, "Implementation notes").
        T = rews.shape[0]
        adv = torch.zeros(T, device=rews.device)
        last = torch.tensor(0.0, device=rews.device)
        for t in reversed(range(T)):
            next_val = vals[t + 1] if t + 1 < T else 0.0
            nonterm = 1.0 - dones[t]
            delta = rews[t] + gamma * next_val * nonterm - vals[t]
            last = delta + gamma * lam * nonterm * last
            adv[t] = last
        return adv, adv + vals

    def _loss_step(self, states, actions, old_logprobs, advantages, returns):
        logprobs, values, entropy = self.policy.evaluate(states, actions)
        ratios = torch.exp(logprobs - old_logprobs)
        surr1 = ratios * advantages
        surr2 = torch.clamp(ratios, 1 - self.cfg.eps_clip, 1 + self.cfg.eps_clip) * advantages
        loss = (-torch.min(surr1, surr2) + 0.5 * self.mse(values.view(-1), returns)
                - self.cfg.ent_coef * entropy).mean()
        self.optimizer.zero_grad()
        loss.backward()
        if self.cfg.max_grad_norm > 0.0:
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

    def update(self):
        b, dev = self.buffer, self.device
        states = torch.squeeze(torch.stack(b.states)).detach()
        actions = torch.squeeze(torch.stack(b.actions)).detach()
        old_logprobs = torch.squeeze(torch.stack(b.logprobs)).detach()
        old_values = torch.squeeze(torch.stack(b.state_values)).detach()
        rewards = torch.tensor(b.rewards, dtype=torch.float32, device=dev)
        dones = torch.tensor(b.is_terminals, dtype=torch.float32, device=dev)
        advantages, returns = self.compute_gae(rewards, old_values, dones, self.cfg.gamma, self.cfg.lam)

        if self.cfg.use_minibatch:
            n = states.shape[0]
            for _ in range(self.cfg.K_epochs):
                perm = torch.randperm(n, device=dev)
                for start in range(0, n, self.cfg.minibatch_size):
                    idx = perm[start:start + self.cfg.minibatch_size]
                    mb_adv = advantages[idx]
                    if mb_adv.numel() > 1:
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                    self._loss_step(states[idx], actions[idx], old_logprobs[idx], mb_adv, returns[idx])
        else:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            for _ in range(self.cfg.K_epochs):
                self._loss_step(states, actions, old_logprobs, advantages, returns)

        self.policy_old.load_state_dict(self.policy.state_dict())
        b.clear()

    def save(self, path):
        torch.save(self.policy_old.state_dict(), path)

    def load(self, path):
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.policy_old.load_state_dict(state)
        self.policy.load_state_dict(state)


def train_ppo(cfg: PPOConfig, out_dir="runs", device="cpu"):
    set_seed(cfg.seed)
    run_dir = get_run_dir(out_dir, cfg.algo, cfg.seed)
    cfg.save(run_dir)
    ckpt, rms_path = os.path.join(run_dir, "ppo_model.pth"), os.path.join(run_dir, "obs_rms.npz")

    env = make_env(seed=cfg.seed)
    state_dim, action_dim = env.observation_space.shape[0], env.action_space.shape[0]
    obs_rms = RunningMeanStd((state_dim,)) if cfg.normalize_obs else None
    rew_rms = RunningMeanStd((1,)) if cfg.normalize_rew else None
    agent = PPO(state_dim, action_dim, cfg, device)
    log = TrainLogger(os.path.join(run_dir, "ppo_log.csv"), cfg)

    def save():
        agent.save(ckpt)
        if obs_rms is not None:
            obs_rms.save(rms_path)

    time_step, ret_running = 0, 0.0
    while time_step < cfg.max_training_timesteps:
        state, _ = env.reset()
        if obs_rms is not None:
            state = obs_rms.normalize(state)
        ep_return = 0.0

        for _ in range(cfg.max_ep_len):
            action = agent.select_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            if obs_rms is not None:
                state = obs_rms.normalize(state)
            done = terminated or truncated

            train_reward = reward
            if rew_rms is not None:  # scale by running std of the discounted return
                ret_running = ret_running * cfg.gamma + reward
                rew_rms.update(np.array([ret_running]))
                train_reward = float(np.clip(reward / np.sqrt(rew_rms.var[0] + 1e-8), -10.0, 10.0))
                if done:
                    ret_running = 0.0

            agent.buffer.rewards.append(train_reward)
            agent.buffer.is_terminals.append(done)
            time_step += 1
            ep_return += reward

            if time_step % cfg.update_timestep == 0:
                if cfg.anneal_lr:
                    frac = max(0.1, 1.0 - time_step / cfg.max_training_timesteps)
                    agent.optimizer.param_groups[0]["lr"] = cfg.lr_actor * frac
                    agent.optimizer.param_groups[1]["lr"] = cfg.lr_critic * frac
                agent.update()
            if not cfg.learn_std and time_step % cfg.action_std_decay_freq == 0:
                agent.decay_action_std()
            log.step(time_step)
            if time_step % cfg.save_model_freq == 0:
                save()
            if done or time_step >= cfg.max_training_timesteps:
                break
        log.episode_end(ep_return)

    save()
    log.close()
    env.close()
