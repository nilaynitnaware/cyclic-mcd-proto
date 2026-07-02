# Local Experiment Artifacts

This directory is the only home for the GPU-first cyclic MCD experiment runs.

Current note: the intermediate rewards in the active 10-node campaign are not scaled properly, so treat reward-based comparisons and reward curves from those runs with caution.

- `internal_ablations_10node/` contains the current 10-node internal ablation campaign.
- `sota_10node/` is reserved for later baseline-vs-SOTA comparisons.
- `run_internal_ablations.py` launches the current 18-run internal campaign.
- `aggregate_metrics.py` builds campaign-level summary files under
  `internal_ablations_10node/metrics/`.
