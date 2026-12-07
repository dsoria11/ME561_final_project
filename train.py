"""Train the PPO, SAC and DDPG configurations from the report on your own machine.

    python train.py --all --workers 7                  # all 28 runs, 7 at a time on CPU
    python train.py --variants sac --seeds 0           # one run
    python train.py --variants ppo_norm --steps 20000  # quick test
    python train.py --help                             # all options

Results go to runs/<variant>_seed_<seed>/. Push runs/ to GitHub, then use
notebooks/plots_and_videos.ipynb in Colab for the figures and videos.
"""
from humanoid_rl.train import main

if __name__ == "__main__":
    main()
