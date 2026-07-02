## Archived Experiment

This directory contains the stopped `n=5` covariance-initialized adjacency-only campaign that had been living at `cyclic_mcd_proto/experiments/covariance_init_adjacency_h90_n5_b480`.

Experiment summary:
- Date archived: 2026-05-04
- Status: stopped early by user
- SEMs configured: `SEM1`, `SEM2`
- Nodes: `n=5`
- Belief state: `adjacency_only`
- Initial belief mode: `sem_covariance_support`
- Max intervention size: `k=2`
- Episode horizon: `H=90`
- Vectorized envs: `n_envs=8`
- PPO rollout steps: `n_steps=360`
- PPO batch size: `480`
- Total training budget: `100,224,000`
- Eval frequency: `501,120`
- Early-stop minimum steps: `20,044,801`
- Early-stop patience steps: `20,044,800`

Why this was archived:
- The run was stopped after checking the saved best `SEM1` checkpoint.
- That best model was choosing intervention actions only and no structure-edit actions.
- In a deterministic 20-episode analysis rollout, it took `1800` intervention actions and `0` structure actions.
- Those intervention actions were all non-empty, with average intervention size `2.0`.

What is stored here:
- partial campaign artifacts
- the `SEM1` best checkpoint and evaluation outputs
- logs from the stopped training run
- tensorboard event files produced before stopping

`SEM2` had not yet produced a saved best checkpoint when the run was stopped.
