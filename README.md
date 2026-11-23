# LeapBot-CE (CloudEdge)

![LeapBot-CE teaser](docs/figures/teaser.png)

LeapBot-CE is a training and deployment interface for asynchronous cloud–edge world-action models.
A shared foundation backbone stays in the cloud, and each robot keeps a small action expert that
combines the latest arrived cloud representation with what it senses **now**.

A **planning-token codec** compresses the video expert's per-layer KV cache from 36.1 MB to 0.34 MB
(105×) per replan. **Paired-age training** feeds the local expert fresh and stale cloud
representations paired with the same current observations and action target, which teaches it to act
on a representation that is already out of date.

The cloud runs a frozen Wan2.2-TI2V-5B video expert; the edge runs frozen SigLIP-Base grounding, a
proprio encoder, and a 1.02B ActionDiT expert that denoises 32 actions in 10 steps. Only the cloud
path sees aged observations — the edge always acts on the current frame.

## Main results

| Result | Value |
|---|---|
| Planning payload per replan (raw cache → tokens) | 36.1 MB → **0.34 MB** (105×) |
| LIBERO, `D=40` (2× the training window) | **70.7%** vs 91.0% synchronous → **77.7% retention** |
| RoboTwin 2.0, `D=40` / `D=80` (4× the window) | **82.3% / 75.1%** → 93.8% / **85.6% retention** |
| LIBERO at `D=40` without stale-condition supervision | **4.4%** (vs 70.7%) |

![Delay curves](docs/figures/delay_curves.png)

Per-window tables, evaluation-seed spread and reading notes are in
[docs/results.md](docs/results.md); the protocol is in
[docs/evaluation_protocol.md](docs/evaluation_protocol.md).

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

The two files to read first: `src/fastwam/models/wan22/leapbotce.py` (two-stage model, delay
bookkeeping, checkpoint format) and `src/fastwam/models/wan22/cloud_kv_adapter.py` (codec).
[docs/design.md](docs/design.md) maps the rest.

## Installation

```bash
conda create -n leapbot-ce python=3.10 -y
conda activate leapbot-ce
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
  --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
```

For the deployment services add the `deploy` extra: `pip install -e ".[deploy]"`.

## Checkpoints and base assets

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
The Wan2.2 backbone and tokenizer (`Wan-AI/Wan2.2-TI2V-5B`, `Wan-AI/Wan2.1-T2V-1.3B`) are public
and resolved through the Hugging Face cache on first use. File sizes and SHA-256 in
[docs/checkpoints.md](docs/checkpoints.md).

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

Install the upstream RoboTwin checkout at `third_party/RoboTwin`; the policy adapter is linked
automatically at launch. The policy reads the window from the environment:

```bash
export LEAPBOTCE_MAX_DELAY_STEPS=0           # 0 disables delay; sweep {0,10,20,40,60,80}
export LEAPBOTCE_DELAY_SEED=1234             # per-episode RNG seed
export LEAPBOTCE_DELAY_LOG_DIR=./logs/delay  # writes <task>_delay_log.jsonl per replan

python experiments/robotwin/run_robotwin_manager.py \
  task=robotwin_all_leapbotce_codec_lora \
  ckpt=assets/weights/step_158206.pt \
  EVALUATION.output_dir=./evaluate_results/robotwin/delay_0
```

Every other knob stays fixed across the sweep — only `LEAPBOTCE_MAX_DELAY_STEPS` changes — which is
what makes the windows comparable. Exact
episode counts, cadence and per-window commands are in
[docs/evaluation_protocol.md](docs/evaluation_protocol.md).

## Delay protocol

At each replan the evaluator samples `k ~ U{1, ..., min(D, H_t)}` and retrieves **all** views and
proprioception from the same historical entry; history resets per episode. The realised delay is
logged per replan so a run can be audited against the requested window. `D=0` is the synchronous
case and must be run alongside any delayed number.

## Training

Both recipes train LoRA (q/k/v/o, rank 16) and the KV codec jointly with the action expert from
step 0, cold-started from the released Fast-WAM unconditional weight:

```bash
bash scripts/train_zero1.sh 8 task=libero_all_leapbotce_codec_lora seed=42
bash scripts/train_zero1.sh 8 task=robotwin_all_leapbotce_codec_lora seed=42
```

Batch sizes, learning rates, delay window and checkpoint intervals are tabulated in
[docs/training.md](docs/training.md).

## Deployment

`deploy_cloudedge/` runs the two stages as separate FastAPI services with a compact binary wire
format (`LBC1`). `run_local_debug.sh` brings both up on one host for a smoke test; the measurement
conventions for real two-host runs are in [deploy_cloudedge/README.md](deploy_cloudedge/README.md).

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
