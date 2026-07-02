# Upper-Triangular n=5, H=30, 100M-NoPat Run

This directory contains the stopped `n=5`, `H=30`, upper-triangular covariance-init adjacency-only campaign started on 2026-05-14.

Condition:

- campaign: `covariance_init_adjacency_upper_tri_h30_n5_b480_100m_nopat_2026_05_14_011220`
- condition: `adjacency_covariance_upper_tri_init_n5_h30_k2_b480_100m_nopat`
- `n = 5`
- `H = 30`
- `k = 2`
- `total_steps = 100000320`
- `n_steps = 120`
- `n_envs = 8`
- `batch_size = 480`
- `eval_frequency = 167040`
- no early-stop patience

## SEM1

Useful path:

- `SEM1/adjacency_covariance_upper_tri_init_n5_h30_k2_b480_100m_nopat/`

Saved final evaluation used the best checkpoint rather than the final model:

- best checkpoint timestep: `18374400`
- eval model source: `best_model`

Saved final evaluation metrics from `eval_metrics.json`:

- `eval_d_shd_mean = 9.3`
- `eval_normalized_d_shd_mean = 0.4650000102818012`
- `eval_f1_mean = 0.6588460206985474`
- `eval_precision_mean = 0.5613174274563789`
- `eval_recall_mean = 0.8170446306467056`
- `eval_auroc_mean = 0.48400079309940336`
- `eval_auprc_mean = 0.7416810184717179`
- `eval_intervention_actions_mean = 13.7`
- `eval_structure_actions_mean = 16.3`
- single-episode normalized dSHD: `0.30000001192092896`

Best recorded eval metrics from `best_eval_metrics.json`:

- timestep: `18374400`
- `eval_d_shd_mean = 7.5`
- `eval_normalized_d_shd_mean = 0.37500000596046446`
- `eval_f1_mean = 0.7441947877407074`
- `eval_precision_mean = 0.6561719611287117`
- `eval_recall_mean = 0.878940436244011`
- `eval_auroc_mean = 0.5369206219911575`
- `eval_auprc_mean = 0.807556203007698`
- `eval_intervention_actions_mean = 12.6`
- `eval_structure_actions_mean = 17.4`
- single-episode normalized dSHD at that checkpoint: `0.45000001788139343`

## SEM2

Useful path:

- `SEM2/adjacency_covariance_upper_tri_init_n5_h30_k2_b480_100m_nopat/`

This experiment is not useful for interpretation.

Reason:

- for `SEM2`, the graph generator uses `expected_density = 5.0`
- with `n = 5`, this makes the per-parent probability clip to `1.0`
- so the generator deterministically produces the complete directed graph excluding self-loops

Because of that, the `SEM2` regime here is effectively a fixed fully connected support pattern rather than a meaningful varying graph family, so these results should not be treated as informative.

At the time the run was stopped:

- best eval reward in `training_status.json`: `-0.055000001937150954`
- best checkpoint timestep: `17205120`
- training log had reached about `23867520` timesteps in `SEM2`
