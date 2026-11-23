# LeapBot-CE (CloudEdge)

LeapBot-CE is a cloud–edge split vision-language-action policy that keeps working when the
observation stream is delayed by network latency.

A cloud-side video world model (a frozen Wan2.2-TI2V-5B video expert) encodes the **delayed**
observation and compresses its per-layer video KV cache into a small planning payload `z`
(≈0.34 MB bf16 per replan, versus ≈36 MB for the raw 30-layer cache). The edge receives `z` and
denoises a 32-action chunk with an ActionDiT head conditioned on `[z, edge prefix, action tokens]`,
where the edge prefix comes from **current** camera frames through a frozen SigLIP-Base encoder.
Only the cloud path sees stale observations; the edge always acts on what the robot sees now.

This repository contains the model code, the training recipes, the evaluation harness for RoboTwin
2.0 and LIBERO, and the deployment stack used for the latency/bandwidth measurements.

## Results

### RoboTwin 2.0 (50 tasks × 50 episodes per delay window)

Latency is simulated by ageing the input stream: at every replan each observation entry is drawn
from `k ~ U{1..D}` steps in the past (see [docs/evaluation_protocol.md](docs/evaluation_protocol.md)).
Both our method and the reported baselines execute 8 actions per replan.

| replan | D=0 | D=10 | D=20 | D=40 | D=60 | D=80 | Retention (D40/D0) |
|---|---|---|---|---|---|---|---|
| **8 (main protocol)** | **87.72** | **86.08** | **85.28** | **82.32** | **79.80** | **75.12** | **93.8%** |
| 24 (native Fast-WAM cadence) | 86.96 | 85.84 | 85.16 | 80.88 | – | – | 93.0% |

### LIBERO (four suites, 2,000 episodes per window, mean ± sample std over 3 evaluation seeds)

| D=0 | D=10 | D=20 | D=40 |
|---|---|---|---|
| 89.90 ± 0.53 | 83.53 ± 0.75 | 79.63 ± 0.88 | 69.48 ± 1.08 |

The ± values are **evaluation-seed** variation of a single training weight, not training-seed
variance. RoboTwin numbers come from one training seed; episode-level Wilson 95% intervals are at
most ±2.0 pp there.

## Repository layout

```
configs/                 Hydra configs (model, data, task recipes, simulator evaluation)
src/fastwam/             Model package (Wan2.2 video expert, MoT, ActionDiT, KV codec, LoRA,
                         datasets, trainer).  The package keeps its upstream name.
experiments/libero/      LIBERO evaluation (single task, delayed protocol, multi-GPU manager)
experiments/robotwin/    RoboTwin evaluation launcher + the policy adapter RoboTwin loads
deploy_cloudedge/        Two-service cloud/edge deployment (FastAPI + LBC1 wire format)
scripts/                 Training launchers, text-embedding precompute, delay summariser
tests/                   Unit and integration tests for the split and the delay bookkeeping
docs/                    Design, evaluation protocol, training, checkpoints, results
```

## Installation

```bash
conda create -n leapbot-ce python=3.10 -y
conda activate leapbot-ce
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
```

`torch` and `torchvision` are pinned to the CUDA 12.8 wheels, so install them from the PyTorch index
first; `pip install -e` then resolves the rest. For the deployment services add the `deploy` extra:
`pip install -e ".[deploy]"`.

## Checkpoints and base assets

Two released checkpoints, each in a self-contained Hugging Face repository:

| Benchmark | Hugging Face repo | Checkpoint |
|---|---|---|
| RoboTwin 2.0 | [`DaojiePENG/leapbot-ce-robotwin2`](https://huggingface.co/DaojiePENG/leapbot-ce-robotwin2) | `weights/step_158206.pt` |
| LIBERO | [`DaojiePENG/leapbot-ce-libero`](https://huggingface.co/DaojiePENG/leapbot-ce-libero) | `weights/step_032544.pt` |

A checkpoint stores **trainable parameters only** (ActionDiT action expert, edge vision projector,
proprio encoder, KV codec, video LoRA). The frozen experts are rebuilt at load time, so download the
whole snapshot, not just `weights/`:

```bash
hf download DaojiePENG/leapbot-ce-robotwin2 --local-dir assets     # ≈16.5 GB
```

which yields `assets/weights/`, `assets/base/` (ActionDiT, Fast-WAM video expert, SigLIP-Base),
`assets/config.yaml` and `assets/dataset_stats.json`. The in-tree configs point at this layout.

The Wan2.2 backbone and tokenizer (`Wan-AI/Wan2.2-TI2V-5B`, `Wan-AI/Wan2.1-T2V-1.3B`) are public and
are resolved through the Hugging Face cache on first use rather than redistributed.
See [docs/checkpoints.md](docs/checkpoints.md) for file sizes and SHA-256 checksums.

## Evaluation

### LIBERO

```bash
export LIBERO_CONFIG_PATH="$PWD/.libero"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH="$PWD/third_party/LIBERO:$PWD/src:$PWD:$PYTHONPATH"

python experiments/libero/run_libero_manager.py \
  task=libero_all_leapbotce_codec_lora \
  ckpt=assets/weights/step_032544.pt \
  EVALUATION.max_delay_steps=0 \
  EVALUATION.num_trials=50 \
  EVALUATION.output_dir=./evaluate_results/libero/delay_0
```

Repeat with `EVALUATION.max_delay_steps` in `{10, 20, 40}` and summarise with
`python scripts/summarize_leapbotce_delays.py <results dir>`.

### RoboTwin 2.0

Install the upstream RoboTwin checkout at `third_party/RoboTwin` and place the policy adapter where
RoboTwin looks for policies (`experiments/robotwin/eval_robotwin_leapbotce_single.py` links it
automatically at launch):

```bash
python experiments/robotwin/run_robotwin_manager.py \
  task=robotwin_all_leapbotce_codec_lora \
  ckpt=assets/weights/step_158206.pt \
  EVALUATION.output_dir=./evaluate_results/robotwin/delay_0
```

The delay window is read from the environment by the policy adapter:

```bash
export LEAPBOTCE_MAX_DELAY_STEPS=40          # 0 disables delay
export LEAPBOTCE_DELAY_SEED=1234             # per-episode RNG seed
export LEAPBOTCE_DELAY_LOG_DIR=./logs/delay  # writes <task>_delay_log.jsonl per replan
```

`LEAPBOTCE_MAX_DELAY_STEPS` is what the sweep varies across `D ∈ {0, 10, 20, 40, 60, 80}`; every
other knob stays fixed, which is what makes the windows comparable.

## Delay protocol

At each replan the evaluator samples `k ~ U{1, ..., min(D, H_t)}` where `H_t` is the available
history, and retrieves **all** views and proprioception from the same historical entry. Episodes
reset the history. Delay zero is the synchronous case. The realised delay is logged per replan so a
run can be audited against the requested window. Full details, including the exact episode counts
and cadence per benchmark, are in [docs/evaluation_protocol.md](docs/evaluation_protocol.md).

## Training

The two released recipes are
`configs/task/robotwin_all_leapbotce_codec_lora.yaml` and
`configs/task/libero_all_leapbotce_codec_lora.yaml`: LoRA (q/k/v/o, rank 16) and the KV codec are
trained jointly with the action expert from step 0, cold-started from the released Fast-WAM
unconditional weight. See [docs/training.md](docs/training.md).

```bash
bash scripts/train_zero1.sh 8 task=libero_all_leapbotce_codec_lora seed=42
```

## Deployment

`deploy_cloudedge/` runs the two stages as separate services with a compact binary wire format
(`LBC1`), and includes the client used for the latency and bandwidth measurements. See
[deploy_cloudedge/README.md](deploy_cloudedge/README.md).

## Tests

```bash
pytest -q tests/
```

## Citation

```bibtex
@inproceedings{leapbotce2026,
  title     = {TODO: paper title},
  author    = {TODO},
  booktitle = {TODO},
  year      = {2026}
}
```

The citation block will be filled in with the camera-ready metadata at publication.

## License and acknowledgements

MIT (see `LICENSE` and `NOTICE`). The model builds on Wan2.2-TI2V-5B (Apache-2.0) and on the Fast-WAM
release; SigLIP-Base, the LeRobot dataset utilities, RoboTwin and LIBERO keep their upstream
licenses.
