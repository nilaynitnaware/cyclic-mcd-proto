## Experiment Notes

This run is the `k = 1` companion to the first covariance-edge-feature experiment.

It includes:

- covariance as an additional edge feature in the observation
- the normalized intervention-count feature in the observation
- single-node interventions only: `max_intervention_size = 1`

## Configuration Summary

- `sem_type = SEM1`
- `n_nodes = 5`
- `belief_state_type = adjacency_only`
- `initial_belief_mode = sem_covariance_support_upper_tri`
- `batch_size_per_context = 128`
- `episode_horizon = 30`
- `max_intervention_size = 1`
- `total_steps = 100000320`

## Intervention Reward Notes

For this `k = 1` run, the intervention reward uses the per-node count rule:

- first intervention on a node: positive reward
- second intervention on the same node: neutral reward
- third and later interventions on the same node: penalty

## Stop Notes

This run was stopped manually after reaching a saturation point.

## Best Model Snapshot

Best model checkpoint:

- `best_model_timesteps = 72161280`

Best eval metrics from `best_eval_metrics.json`:

- `eval_reward_mean = -0.3665000259876251`
- `eval_normalized_d_shd_mean = 0.3825000077486038`
- `eval_d_shd_mean = 7.65`
- `eval_precision_mean = 0.6790453404188156`
- `eval_recall_mean = 0.7830904513597489`
- `eval_f1_mean = 0.7213781714439392`
- `eval_auroc_mean = 0.549713522195816`
- `eval_auprc_mean = 0.8035678863525391`
- `eval_intervention_actions_mean = 1.0`
- `eval_structure_actions_mean = 29.0`
- `single_episode_normalized_d_shd = 0.45000001788139343`
