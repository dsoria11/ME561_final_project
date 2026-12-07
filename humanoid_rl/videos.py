"""Record MP4 videos of trained policies (camera tracks the torso).

    python -m humanoid_rl.videos --variants sac ppo_norm ddpg_stable ddpg --seed 42
On a headless Linux machine or Colab, set MUJOCO_GL=egl first.
"""
import argparse
import glob
import os

from gymnasium.wrappers import RecordVideo

from .common import make_env
from .evaluate import load_policy
from .experiments import EXPERIMENTS


def record_video(variant, seed, runs_dir="runs", video_dir="videos", n_episodes=1, env_seed=20_000):
    policy = load_policy(variant, seed, runs_dir)
    env = make_env(render_mode="rgb_array", camera_name="track", width=640, height=480)
    prefix = f"{variant}_seed{seed}"
    env = RecordVideo(env, video_folder=video_dir, name_prefix=prefix, episode_trigger=lambda ep: True)
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=env_seed + ep)
        done = False
        while not done:
            obs, _, terminated, truncated, _ = env.step(policy(obs))
            done = terminated or truncated
    env.close()
    return sorted(glob.glob(os.path.join(video_dir, f"{prefix}*.mp4")))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", nargs="+", choices=list(EXPERIMENTS),
                   default=["sac", "ppo_norm", "ppo_obsnorm", "ppo_mb_3m", "ddpg_stable", "ddpg"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="videos")
    a = p.parse_args()
    for v in a.variants:
        print("Saved:", *record_video(v, a.seed, a.runs, a.out))


if __name__ == "__main__":
    main()
