## Experiment Notes

This run is the first experiment in this line that includes covariance as an additional edge feature in the observation.

It also includes the normalized intervention-count feature in the observation:

- `intervention_count / episode_horizon`

## Configuration Summary

- `sem_type = SEM1`
- `n_nodes = 5`
- `belief_state_type = adjacency_only`
- `initial_belief_mode = sem_covariance_support_upper_tri`
- `batch_size_per_context = 128`
- `episode_horizon = 30`
- `max_intervention_size = 2`
- `total_steps = 100000320`

## Observation Notes

The observation for this run includes:

- node features: mean, variance, intervention mask
- edge features: graph belief and empirical covariance
- auxiliary features: normalized time and normalized intervention count

## Stop Notes

This run was stopped manually after reaching a saturation point.

## Best Model Snapshot

Best model checkpoint:

- `best_model_timesteps = 11692800`

Best eval metrics from `best_eval_metrics.json`:

- `eval_reward_mean = -0.31588889956474303`
- `eval_normalized_d_shd_mean = 0.3550000064074993`
- `eval_d_shd_mean = 7.1`
- `eval_precision_mean = 0.679601737856865`
- `eval_recall_mean = 0.8940838873386383`
- `eval_f1_mean = 0.7645570874214173`
- `eval_auroc_mean = 0.506061601638794`
- `eval_auprc_mean = 0.8230928093194961`
- `eval_intervention_actions_mean = 10.65`
- `eval_structure_actions_mean = 19.35`
- `single_episode_normalized_d_shd = 0.25`
