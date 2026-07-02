## Archived Experiment

This directory contains the previous covariance-initialized adjacency-only campaign that had been living at `cyclic_mcd_proto/experiments/covariance_init_adjacency_h90`.

Experiment summary:
- Date archived: 2026-05-04
- SEMs: `SEM1`, `SEM2`
- Nodes: `n=10`
- Belief state: `adjacency_only`
- Initial belief mode: `sem_covariance_support`
- Max intervention size: `k=2`
- Episode horizon: `H=90`
- Vectorized envs: `n_envs=8`
- PPO rollout steps: `n_steps=360`
- PPO batch size: `320`
- Total training steps: `30,067,200`
- Eval frequency: `1,002,240`
- Early-stop minimum steps: `10,022,400`
- Early-stop patience steps: `3,006,720`

What is stored here:
- per-run artifacts for `SEM1` and `SEM2`
- saved models (`best_model.zip`, `final_model.zip`)
- evaluation outputs
- tensorboard event files
- aggregated campaign metrics
- the original launcher logs

This archive was created before starting the new `n=5`, adjacency-only, `k=2`, `batch_size=480` campaign so the old results stay intact.
