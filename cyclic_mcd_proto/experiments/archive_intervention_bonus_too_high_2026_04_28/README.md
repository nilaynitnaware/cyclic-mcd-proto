# Archived Run: Intervention Bonus Too High

This folder contains the partial ablation outputs moved aside on April 28, 2026.

## Why this run was stopped

The current reward shaping made intervention actions too attractive relative to graph-edit actions.

## What went wrong

- We added an intermediate intervention reward:
  `r_t = lambda_intervention * 1{|I_t| > 0}`
- With `lambda_intervention = 0.05` and horizon `H = 20`, an intervention-only policy can collect about `+1.0` reward per episode without doing any structure edits.
- Action tracing on the current baseline checkpoint showed:
  - intervention actions on every step
  - non-empty interventions on every step
  - zero structure-edit actions
- The reward improved numerically, but the actual graph-recovery metrics did not improve in a meaningful way.

## Main takeaway

The intervention bonus was too high for this setup and dominated policy behavior, pushing the agent toward intervention-only strategies instead of learning graph edits.

These artifacts are kept for debugging/reference and should not be mixed with future reruns.
