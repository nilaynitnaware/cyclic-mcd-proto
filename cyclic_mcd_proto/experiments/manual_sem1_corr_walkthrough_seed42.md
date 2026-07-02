# Manual SEM1 Correlation Walkthrough

This note records the six correlation matrices from the hand-execution exercise on one fixed sampled run.

## Setup

- `sem_type = SEM1`
- `seed = 42`
- `n_nodes = 5`
- `max_intervention_size = 1`
- `initial_belief_mode = sem_corr_topk`
- `obs_use_corr_instead_of_cov = True`
- `obs_corr_clip = 1.0`
- `obs_corr_tiny_threshold = 0.001`

These are the model-facing correlation edge-feature blocks, after the final observation-time sanitization:

- diagonal zeroed
- clipped to `[-1, 1]`
- entries with absolute value `< 0.001` set to `0`

## 1. Initial Observation

```text
    0        1        2        3        4
0 [ 0.0000 -0.4378  0.6676 -0.2402  0.5754 ]
1 [ -0.4378  0.0000 -0.3356  0.0177  0.0000 ]
2 [ 0.6676 -0.3356  0.0000 -0.1369  0.2271 ]
3 [ -0.2402  0.0177 -0.1369  0.0000 -0.4078 ]
4 [ 0.5754  0.0000  0.2271 -0.4078  0.0000 ]
```

## 2. After `intervene on 1`

```text
    0        1        2        3        4
0 [ 0.0000  0.0000  0.5548 -0.1207  0.7031 ]
1 [ 0.0000  0.0000  0.0000  0.0000  0.0000 ]
2 [ 0.5548  0.0000  0.0000 -0.1835  0.3125 ]
3 [ -0.1207  0.0000 -0.1835  0.0000 -0.2103 ]
4 [ 0.7031  0.0000  0.3125 -0.2103  0.0000 ]
```

## 3. After `intervene on 2`

```text
    0        1        2        3        4
0 [ 0.0000 -0.5513  0.0000  0.0000  0.5942 ]
1 [ -0.5513  0.0000  0.0000 -0.1655 -0.0866 ]
2 [ 0.0000  0.0000  0.0000  0.0000  0.0000 ]
3 [ 0.0000 -0.1655  0.0000  0.0000 -0.2403 ]
4 [ 0.5942 -0.0866  0.0000 -0.2403  0.0000 ]
```

## 4. After `intervene on 4`

This is after the two structure actions:

- `delete 3 -> 0`
- `reverse 3 -> 2`

```text
    0        1        2        3        4
0 [ 0.0000 -0.5407  0.4999 -0.1397  0.0000 ]
1 [ -0.5407  0.0000 -0.3118 -0.1180  0.0000 ]
2 [ 0.4999 -0.3118  0.0000 -0.2963  0.0000 ]
3 [ -0.1397 -0.1180 -0.2963  0.0000  0.0000 ]
4 [ 0.0000  0.0000  0.0000  0.0000  0.0000 ]
```

## 5. After `intervene on 3`

```text
    0        1        2        3        4
0 [ 0.0000 -0.6239  0.5007  0.0000  0.4576 ]
1 [ -0.6239  0.0000 -0.3687  0.0000 -0.0564 ]
2 [ 0.5007 -0.3687  0.0000  0.0000  0.1319 ]
3 [ 0.0000  0.0000  0.0000  0.0000  0.0000 ]
4 [ 0.4576 -0.0564  0.1319  0.0000  0.0000 ]
```

## 6. After `intervene on 0`

```text
    0        1        2        3        4
0 [ 0.0000  0.0000  0.0000  0.0000  0.0000 ]
1 [ 0.0000  0.0000 -0.0251 -0.1629  0.4320 ]
2 [ 0.0000 -0.0251  0.0000 -0.3024  0.1180 ]
3 [ 0.0000 -0.1629 -0.3024  0.0000 -0.3781 ]
4 [ 0.0000  0.4320  0.1180 -0.3781  0.0000 ]
```
