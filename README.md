# Humanoid Walking with PPO, SAC and DDPG (from scratch)

ME 461/561 Learning-Based Control for Robotics — Final Project (Project 1: Humanoid Walking)
David Soria, University of New Mexico

This repository benchmarks three model-free reinforcement learning algorithms on Gymnasium's
[`Humanoid-v5`](https://gymnasium.farama.org/environments/mujoco/humanoid/) task: a 3D bipedal robot that must
walk forward without falling. **PPO, SAC and DDPG (plus TD3-style variants) are implemented from scratch in
PyTorch**, with no RL libraries. All methods use the same 2 × 256 MLPs, a 1M-step budget and 3 random seeds.
Seven ablations test which implementation choices close the gap between PPO/DDPG and SAC.

- Report: [`report/ME561_Final_Report.pdf`](report/ME561_Final_Report.pdf)
- Google Colab Notebook (runs everything): [`notebooks/ME561_Final_Project.ipynb`](notebooks/ME561_Final_Project.ipynb)
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dsoria11/ME561_final_project/blob/main/notebooks/ME561_Final_Project.ipynb)
- Videos: [`videos/`](videos/)

## Results

Deterministic evaluation, 10 episodes per seed on held-out environment seeds, mean ± std over 3 seeds
(`ppo_mb_3m`: 1 seed).

| Configuration | Steps | Return | Episode length | Distance (m) | Speed (m/s) |
|---|---|---|---|---|---|
| **sac** (baseline) | 1M | **5358.31 ± 23.95** | **1000.00 ± 0.00** | **7.32 ± 0.39** | 0.49 ± 0.03 |
| ppo_norm | 1M | 3700.17 ± 2108.52 | 689.47 ± 389.68 | 5.23 ± 3.65 | 0.47 ± 0.21 |
| ppo_obsnorm | 1M | 2696.54 ± 2205.07 | 478.63 ± 355.72 | 5.54 ± 6.74 | 0.59 ± 0.41 |
| ppo_mb | 1M | 828.56 ± 180.94 | 158.03 ± 34.98 | 1.20 ± 0.32 | 0.49 ± 0.11 |
| ppo_mb_3m (n = 1) | 3M | 755.78 | 146.10 | 1.25 | 0.58 |
| ddpg_stable | 1M | 624.27 ± 67.58 | 136.83 ± 14.20 | 0.06 ± 0.13 | 0.03 ± 0.06 |
| ppo (baseline) | 1M | 559.54 ± 89.26 | 113.13 ± 17.73 | 0.27 ± 0.18 | 0.15 ± 0.12 |
| ddpg_twin_no_cdq | 1M | 308.95 ± 6.78 | 70.40 ± 3.11 | 0.01 ± 0.25 | 0.04 ± 0.26 |
| ddpg_twin (TD3) | 1M | 222.43 ± 71.14 | 47.53 ± 13.09 | 0.29 ± 0.19 | 0.36 ± 0.22 |
| ddpg (baseline) | 1M | 67.01 ± 12.34 | 16.20 ± 2.84 | 0.06 ± 0.14 | 0.21 ± 0.48 |

Key findings:
- **SAC** survives the full 1000-step episode on every seed, with almost no spread across seeds.
- **Normalization is what PPO needed.** Observation normalization, reward scaling and gradient clipping
  (`ppo_norm`) raise PPO from 560 to 3700 (69% of SAC), but results vary widely across seeds.
- **Adding minibatches, a learned σ and LR annealing hurt PPO** (`ppo_mb`), even with 3× the training steps.
- **DDPG fails** without stabilization (falls in ~16 steps). Stabilizing it helps 9×; the TD3 changes did not help further in this setup.
- About 93% of SAC's return is the +5/step alive bonus, so the learned gait is cautious (~0.5 m/s).

| Baseline learning curves | Ablation results |
|---|---|
| ![](results/figures/baseline_learning_curves.png) | ![](results/figures/ppo_ablation_bar.png) |

Gait metrics (drift, torso wobble, action jerk, effort per meter, leg symmetry) are in
[`results/gait_metrics.csv`](results/gait_metrics.csv) and Table 3 of the report.

## Repository layout

```
humanoid_rl/
  config.py        # PPOConfig, SACConfig, DDPGConfig (hyperparameters)
  experiments.py   # the 10 configurations and seeds used in the report
  common.py        # seeding, env creation, running mean/std, CSV logging
  ppo.py           # PPO: clipped surrogate, GAE, optional minibatches / learned std
  sac.py           # SAC: twin critics, tanh-squashed Gaussian actor, auto-tuned temperature
  ddpg.py          # DDPG with optional TD3 features (twin critics, policy delay, target smoothing)
  train.py         # CLI: train one run, a list of runs, or everything in parallel
  evaluate.py      # CLI: deterministic evaluation + gait metrics -> results/*.csv
  plots.py         # CLI: learning curves and ablation bar charts -> results/figures/
  videos.py        # CLI: record MP4s of trained policies
notebooks/         # Colab notebook that runs the whole pipeline
runs/              # trained checkpoints, configs and training logs (one folder per variant/seed)
results/           # evaluation tables and figures
videos/            # recorded walking videos
report/            # final report and slides
tests/smoke_test.py
```

Each run folder `runs/<variant>_seed_<seed>/` contains `config.json` (exact hyperparameters),
`<algo>_log.csv` (average training return every 2,000 steps), `<algo>_model.pth` (final checkpoint) and,
for normalized variants, `obs_rms.npz` (observation statistics needed to evaluate the policy).

## Installation

Python 3.10+.

```bash
git clone https://github.com/dsoria11/ME561_final_project.git
cd ME561_final_project
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/smoke_test.py                          # ~3 min end-to-end check on CPU
```

On headless Linux or Colab, set `export MUJOCO_GL=egl` before recording videos.

## Usage

**Evaluate the trained policies and regenerate the tables and figures** (no training needed):

```bash
python -m humanoid_rl.evaluate        # -> results/eval_per_seed.csv, eval_summary.csv, gait_metrics.csv
python -m humanoid_rl.plots           # -> results/figures/*.png, *.pdf
python -m humanoid_rl.videos --variants sac ppo_norm ddpg_stable ddpg --seed 42
```

**Train:**

```bash
python -m humanoid_rl.train --variants sac --seeds 0          # one run (1M steps)
python -m humanoid_rl.train --variants ppo ppo_norm           # all 3 seeds of two variants
python -m humanoid_rl.train --all --workers 7                 # all 28 runs, 7 in parallel on CPU
python -m humanoid_rl.train --variants sac --seeds 0 --steps 20000 --out runs_demo   # quick test
```

New runs write to `runs/` by default and overwrite a run folder with the same name; use `--out` to keep them separate.

### Configurations

| Variant | Changes from its baseline |
|---|---|
| `ppo` | Full-batch PPO, 20 epochs per 4,000-step rollout, fixed σ decayed 0.2 → 0.05 (reaches 0.1 at 1M steps) |
| `ppo_obsnorm` | + running observation normalization (clipped to ±10) |
| `ppo_norm` | + reward scaling by running return std (clipped to ±10), gradient-norm clip 0.5 |
| `ppo_mb` | + minibatches of 64 × 10 epochs, learned log σ, LR annealing, actor/critic LR 3e-4, no entropy bonus |
| `ppo_mb_3m` | `ppo_mb` for 3M steps (seed 42 only) |
| `sac` | Twin critics, auto-α, 1 update every 2 steps |
| `ddpg` | Single critic, Gaussian noise σ = 0.1 × 0.4, 50 updates every 50 steps |
| `ddpg_stable` | + observation normalization, grad clip 1.0, actor/critic LR 1e-4 / 3e-4, noise 0.15, updates start at 10k, 1 update every step |
| `ddpg_twin` | `ddpg_stable` + twin critics, policy delay 2, target smoothing (TD3), actor LR 3e-4 |
| `ddpg_twin_no_cdq` | `ddpg_twin` without the twin critic (leave-one-out) |

Full values are in `humanoid_rl/experiments.py` and each run's `config.json`.

### Compute

Baselines ran on Google Colab with an NVIDIA L4 GPU (per seed: PPO ≈ 48 min, SAC ≈ 1 h 52 min,
DDPG ≈ 1 h 52 min). Ablations ran on an 8-core AMD Ryzen 7 5700X, 7 runs in parallel on CPU
(e.g. `ppo_norm` ≈ 29 min, `ddpg_stable` ≈ 4 h 13 min per seed). The networks are small, so a CPU is
about as fast as a GPU per run and allows many runs in parallel.

## Implementation notes

- **Time limits.** SAC and DDPG store only `terminated` (not `truncated`) in the replay buffer, so the 1000-step
  time limit still bootstraps the next state's value. PPO treats both as episode ends, and the last step of each
  4,000-step rollout bootstraps with a value of 0.
- **PPO entropy bonus.** With a fixed (scheduled) σ the entropy term is constant, so `ent_coef` only has an effect
  when `learn_std=True`.
- **DDPG observation normalization** uses the running statistics at the time a transition is stored, so older
  buffer entries were normalized with older statistics.
- **Reproducibility.** Seeds fix NumPy, PyTorch and the environment, but GPU kernels and CPU-vs-GPU differences
  mean re-running will give close, not bit-identical, numbers.

## References

- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017. · Schulman et al., *GAE*, ICLR 2016.
- Haarnoja et al., *Soft Actor-Critic*, ICML 2018; *Soft Actor-Critic Algorithms and Applications*, 2018.
- Lillicrap et al., *Continuous Control with Deep RL (DDPG)*, ICLR 2016.
- Fujimoto et al., *Addressing Function Approximation Error in Actor-Critic Methods (TD3)*, ICML 2018.
- Engstrom et al., *Implementation Matters in Deep RL*, ICLR 2020.
- Todorov et al., *MuJoCo*, IROS 2012. · Farama Foundation, *Gymnasium Humanoid-v5*.

## License

MIT — see [LICENSE](LICENSE).
