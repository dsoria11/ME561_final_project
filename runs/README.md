# runs/

One folder per trained configuration and seed, e.g. `sac_seed_0/`:

| File | Contents |
|---|---|
| `config.json` | exact hyperparameters of the run |
| `<algo>_log.csv` | average training return every 2,000 env steps (`episode,timestep,reward`) |
| `<algo>_model.pth` | final checkpoint |
| `obs_rms.npz` | observation mean/variance (normalized variants only; required for evaluation) |

The folders from the report go here (copied from `MyDrive/me561/Humanoid-v5/` on Google Drive).
