## Archived Baseline

This archive preserves the partial upper-triangular `n=5`, `k=2` run that was stopped on 2026-05-07 before the GPU-hot-path refactor.

Baseline observations from the stopped run:
- sustained training throughput: about `650 fps`
- GPU utilization: about `26%`
- CPU usage: about `100%` on one core
- first completed eval: `501120` steps
- first eval behavior: intervention-only so far (`eval_intervention_actions_mean = 90.0`, `eval_structure_actions_mean = 0.0`)

Files kept here:
- `launcher.log`
- `tensorboard.log`
- campaign artifacts written before the stop
