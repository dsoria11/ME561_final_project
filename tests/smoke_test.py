"""Quick end-to-end check (~1-2 min on CPU): trains every variant for a few thousand steps,
then evaluates, plots and saves the results in a temporary folder.

    python tests/smoke_test.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from humanoid_rl.ddpg import train_ddpg  # noqa: E402
from humanoid_rl.evaluate import evaluate_all, summarize  # noqa: E402
from humanoid_rl.experiments import EXPERIMENTS, make_config  # noqa: E402
from humanoid_rl.plots import plot_ablation_bar, plot_curves, PPO_LADDER  # noqa: E402
from humanoid_rl.ppo import train_ppo  # noqa: E402
from humanoid_rl.sac import train_sac  # noqa: E402

TRAIN = {"ppo": train_ppo, "sac": train_sac, "ddpg": train_ddpg}
SMALL = dict(max_training_timesteps=3_000, log_freq=500, print_freq=1_000, save_model_freq=1_500)
FAST = {"ppo": dict(update_timestep=1_000), "sac": dict(start_steps=500, buffer_size=10_000),
        "ddpg": dict(start_steps=500, update_after=500, buffer_size=10_000)}

with tempfile.TemporaryDirectory() as out:
    for variant in EXPERIMENTS:
        algo = variant.split("_")[0]
        seed = EXPERIMENTS[variant][2][0]
        TRAIN[algo](make_config(variant, seed, **SMALL, **FAST[algo]), out_dir=out)

    per_seed = evaluate_all(out, n_episodes=1)
    assert len(per_seed) == len(EXPERIMENTS), per_seed
    main_tbl, gait_tbl = summarize(per_seed)
    print(main_tbl.to_string(index=False))
    plot_curves(out, list(EXPERIMENTS), {}, "smoke test", os.path.join(out, "curves"), max_steps=3_000)
    plot_ablation_bar(per_seed, PPO_LADDER, "smoke test", os.path.join(out, "bar"))
    assert os.path.exists(os.path.join(out, "curves.png"))
    assert not pd.read_csv(os.path.join(out, "sac_seed_0", "sac_log.csv")).empty
print("\nSmoke test passed.")
