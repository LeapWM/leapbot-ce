# Results

All numbers come from the released checkpoints under the protocol in
[evaluation_protocol.md](evaluation_protocol.md). Only the cloud observation is aged; the edge always
sees the current frame.

![Delay curves](figures/delay_curves.png)

## RoboTwin 2.0

50 tasks × 50 episodes = 2,500 episodes per window, one training seed (42), action horizon 32,
8 actions executed per replan.

| Replan interval | D=0 | D=10 | D=20 | D=40 | D=60 | D=80 | Retention D40/D0 |
|---|---|---|---|---|---|---|---|
| 8 (main protocol) | 87.72 | 86.08 | 85.28 | 82.32 | 79.80 | 75.12 | 93.8% |
| 24 (Fast-WAM native cadence) | 86.96 | 85.84 | 85.16 | 80.88 | – | – | 93.0% |

Retention at `D=80` is 85.6%, four times the maximum training delay. Episode-level Wilson 95%
intervals are at most ±2.0 pp per 2,500-episode window. The 24-step row is a reference for the
cadence at which the underlying Fast-WAM policy was originally evaluated; it is not folded into the
8-step column.

## LIBERO

Four suites × 10 tasks × 50 trials = 2,000 episodes per window, 10 environment steps per replan.

| D=0 | D=10 | D=20 | D=40 | Retention D40/D0 |
|---|---|---|---|---|
| 91.0 | 83.7 | 79.7 | 70.7 | 77.7% |

`D=40` is twice the 20-step training window: 70.65% success (1,413/2,000 episodes, Wilson 95%
interval 68.6–72.6%). Three additional evaluation-seed repeats of the same training weight give
89.90 ± 0.53 at `D=0` and 69.48 ± 1.08 at `D=40` (mean ± sample std). Those ± values are
**evaluation-seed** variation, not training-seed variance; no multi-seed training claim is made.

### Per suite (one evaluation seed, 500 episodes per cell)

| Suite | D=0 | D=10 | D=20 | D=40 |
|---|---|---|---|---|
| libero_spatial | 95.6 | 90.2 | 85.6 | 81.0 |
| libero_object | 93.8 | 89.4 | 86.4 | 75.0 |
| libero_goal | 85.4 | 77.2 | 75.2 | 67.2 |
| libero_10 | 89.0 | 77.8 | 71.6 | 59.4 |
| **macro** | **90.95** | **83.65** | **79.70** | **70.65** |

Long-horizon `libero_10` degrades the most, as expected for tasks that depend on scene layout carried
by the aged cloud representation.

## What the ablations separate

| Variant | LIBERO D=0 / D=40 |
|---|---|
| Released paired-age recipe | 91.0 / 70.7 |
| Fresh-only training (no stale branch) | 95.3 / **4.4** |
| Single branch, randomly aged cloud input | 80.1 / 68.3 |
| No current-view prefix (cloud-only attention) | 77.0 / 59.5 |
| Full 36.1 MB cache reference | 91.9 / 69.0 |

Temporal training is the decisive ingredient for delay: a fresh-only policy collapses once the cloud
representation lags, and a randomly aged single branch recovers most of the delayed success at the
cost of synchronous accuracy. Removing the current-view prefix costs success at every delay,
including `D=0`. The 36.1 MB full-cache reference shows the codec gives up almost nothing
(69.0 → 70.7 at `D=40`) while shrinking the payload 105×.

## Reproducing a table

1. Run each window as described in [evaluation_protocol.md](evaluation_protocol.md), with a distinct
   output directory per window so single-task runs never share one.
2. Summarise:

   ```bash
   python scripts/summarize_leapbotce_delays.py ./evaluate_results/libero
   ```

   The summariser reads the per-task `*_results.json` files, computes macro success, retention
   against `D=0` and Wilson 95% intervals, and writes `delay_sweep_summary.json` and
   `delay_sweep_tasks.csv`.

The unit of record is the per-cell log. If a sweep driver copies result files between directories,
re-derive the cell from its own log before aggregating; copied files have previously produced
windows that disagree with their own replan logs.

## Deployment numbers

Latency and bandwidth figures come from the two-service deployment, not from simulation. The
measurement conventions (client-clock durations, retired cross-host fields, stage decomposition) are
in [../deploy_cloudedge/README.md](../deploy_cloudedge/README.md); they are the ones that must be
quoted with any deployment number.
