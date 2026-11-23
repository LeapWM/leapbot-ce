# Results

All numbers below come from the released checkpoints with the protocol in
[evaluation_protocol.md](evaluation_protocol.md). The environment is aged only on the cloud path;
the edge always sees the current frame.

## RoboTwin 2.0

50 tasks × 50 episodes = 2,500 episodes per window, one training seed (42), action horizon 32.

| Replan interval | D=0 | D=10 | D=20 | D=40 | D=60 | D=80 | Retention D40/D0 |
|---|---|---|---|---|---|---|---|
| 8 (main protocol) | 87.72 | 86.08 | 85.28 | 82.32 | 79.80 | 75.12 | 93.8% |
| 24 (Fast-WAM native cadence) | 86.96 | 85.84 | 85.16 | 80.88 | – | – | 93.0% |

Episode-level Wilson 95% intervals are at most ±2.0 pp per 2,500-episode window. The 24-step rows
are a reference for the cadence at which the underlying Fast-WAM policy was originally evaluated;
they are not folded into the 8-step column.

Retention falls smoothly rather than collapsing: at `D=40`, one replan in two sees a frame that is on
average 20 steps old, and the policy keeps 93.8% of its synchronous success rate.

## LIBERO

Four suites × 10 tasks × 50 trials = 2,000 episodes per window, prompt/replan cadence 10
environment steps, mean ± sample std over three evaluation seeds (1235 / 1236 / 1237) of the single
released training weight.

| D=0 | D=10 | D=20 | D=40 |
|---|---|---|---|
| 89.90 ± 0.53 | 83.53 ± 0.75 | 79.63 ± 0.88 | 69.48 ± 1.08 |

Retention at `D=40` is 77.3%. The ± values are **evaluation-seed** variation, not training-seed
variance; no multi-seed training claim is made for LIBERO.

### Per suite (one evaluation seed, 500 episodes per cell)

| Suite | D=0 | D=10 | D=20 | D=40 |
|---|---|---|---|---|
| libero_spatial | 95.6 | 90.2 | 85.6 | 81.0 |
| libero_object | 93.8 | 89.4 | 86.4 | 75.0 |
| libero_goal | 85.4 | 77.2 | 75.2 | 67.2 |
| libero_10 | 89.0 | 77.8 | 71.6 | 59.4 |
| **macro** | **90.95** | **83.65** | **79.70** | **70.65** |

Long-horizon `libero_10` degrades the most under delay, which is the expected direction: its tasks
depend on scene layout that the aged cloud representation carries. The macro row of this single seed
is the closest cell to the three-seed mean above, so small differences between the two tables are
seed spread, not a different protocol.

## Reproducing a table

1. Run each window as described in [evaluation_protocol.md](evaluation_protocol.md). Use a distinct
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
