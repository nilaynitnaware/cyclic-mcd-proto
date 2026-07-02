# Archived Random-Prior Ablation Run

This folder contains the ablation outputs that were moved aside on April 28, 2026 after testing the `random_sem_density` initial belief state.

## Why this run was stopped

The campaign still did not show meaningful graph learning.

## What went wrong

- The discovery metrics remained effectively collapsed across many ablations.
- In the earlier reward setting, intervention-enabled runs often matched each other exactly on graph metrics.
- After adding an intermediate intervention bonus, reward values separated somewhat, but the actual discovery metrics still largely matched.
- Action tracing showed that intervention-enabled policies were choosing intervention actions on every step and taking essentially no structure-edit actions.
- `max_k_0` behaved differently in reward because it could not collect intervention bonus, but its graph metrics still did not indicate meaningful recovery.
- Switching from an empty initial belief state to a random prior with SEM-matched density was a reasonable diagnostic change, but this archived run still did not produce convincing graph-learning separation before we stopped it.

## Main takeaway

The current setup appears to let the policy exploit intervention behavior or collapse into a degenerate regime without actually learning the target graph structure.

Use these artifacts only for debugging/reference and do not mix them with future reruns.
