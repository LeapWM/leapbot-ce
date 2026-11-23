# Evaluation protocol

The delay protocol is the measurement device of this work. It is deliberately simple so that a
third party can reproduce a window from the logs.

## Delay semantics

For a requested window `D`:

- At every replan, sample `k ~ U{1, ..., min(D, H_t)}`, where `H_t` is the number of historical
  entries available in the current episode.
- Retrieve **all** observation entries for that timestep from the same history index: every camera
  view and the proprioceptive state come from `t-k`. Mixing a stale view with fresh proprioception
  inside the cloud path would silently change the experiment.
- The **edge** path always uses the current frame and current proprioception. Only the cloud input
  is aged.
- `D = 0` is the synchronous case and is evaluated first. A delayed number is only meaningful next
  to its own `D = 0`.
- History resets per episode; if the episode is shorter than `k`, the current entry is used and the
  realised delay is logged as what it was.

Both policies and baselines share the same window, instruction set, episode seeds, simulator
version, action horizon and replan cadence. The realised delay (`k` per replan) is written to a
JSONL log so that a run can be audited against its requested window.

## Windows

| Benchmark | Delay windows | Episodes per window |
|---|---|---|
| LIBERO (four suites) | `D ∈ {0, 10, 20, 40}` | 10 tasks × 4 suites × 50 trials = 2,000 |
| RoboTwin 2.0 | `D ∈ {0, 10, 20, 40, 60, 80}` | 50 tasks × 50 trials = 2,500 |

LIBERO windows are evaluated for three evaluation seeds (1235 / 1236 / 1237) on the same training
weight; RoboTwin uses one training seed (42) and one evaluation seed per episode index.

## Execution cadence

| Benchmark | Action horizon | Replan interval |
|---|---|---|
| LIBERO | 32 | 10 environment steps (the standard LFG-style cadence) |
| RoboTwin 2.0 | 32 | 8 actions (main protocol); 24 is the native Fast-WAM cadence |

The cadence is part of the comparison: a baseline that executes a different number of actions per
replan is reported separately and never folded into the same column.

## Running a window

LIBERO (the window is the hydra key `EVALUATION.max_delay_steps`; there is no env variable):

```bash
python experiments/libero/run_libero_manager.py \
  task=libero_all_leapbotce_codec_lora \
  ckpt=assets/weights/step_032544.pt \
  EVALUATION.max_delay_steps=20 \
  EVALUATION.num_trials=50 \
  EVALUATION.output_dir=./evaluate_results/libero/delay_20
```

RoboTwin:

```bash
LEAPBOTCE_MAX_DELAY_STEPS=20 \
LEAPBOTCE_DELAY_LOG_DIR=./logs/delay_20 \
python experiments/robotwin/run_robotwin_manager.py \
  task=robotwin_all_leapbotce_codec_lora \
  ckpt=assets/weights/step_158206.pt \
  EVALUATION.output_dir=./evaluate_results/robotwin/delay_20
```

Seed the policy-side delay RNG with `LEAPBOTCE_DELAY_SEED` (RoboTwin) so that a window is
reproducible per episode: the adapter derives its RNG from `seed + episode_index`.

## Summarising

```bash
python scripts/summarize_leapbotce_delays.py ./evaluate_results/libero
```

The summariser reads the per-delay result files, computes macro success, retention against `D = 0`
and Wilson 95% intervals, and writes `delay_sweep_summary.json` plus `delay_sweep_tasks.csv`.

## Reading the numbers

- Each macro number is an average over tasks and episodes; the episode-level Wilson interval is at
  most ±2.0 pp on RoboTwin windows and is reported in `docs/results.md`.
- Retention is `success(D) / success(0)` for the same benchmark and cadence.
- The ± values in the LIBERO table are variation across **evaluation** seeds of one training
  checkpoint. They are not training-seed variance, and no RoboTwin multi-seed claim is made.
- Per-cell logs are the source of truth during a sweep. Do not aggregate from intermediate summary
  files that a driver may rewrite when several single-task runs share a directory.
