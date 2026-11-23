# Training

Both released checkpoints use the same design: LoRA and the KV codec are trained jointly with the
action expert from step 0, cold-started from the released Fast-WAM unconditional weights. Nothing
is resumed from a converged checkpoint; injecting LoRA into a converged model breaks the
co-adapted video-features x codec x action-expert state (on LIBERO-Spatial, `D=20` fell from 84.4 to
52.0 and only recovered to 76.8 after five epochs, while `D=0` stayed intact).

## Recipes

| | RoboTwin 2.0 | LIBERO |
|---|---|---|
| Config | `configs/task/robotwin_all_leapbotce_codec_lora.yaml` | `configs/task/libero_all_leapbotce_codec_lora.yaml` |
| Data config | `configs/data/robotwin_cloudedge.yaml` | `configs/data/libero_all_cloudedge.yaml` |
| Batch size (per GPU) | 8 | 16 |
| GPUs | 8 | 8 |
| Effective batch | 128 | 128 |
| Learning rate | 1e-4 | 2.8e-4 (sqrt-batch scaling) |
| Schedule | cosine | cosine |
| Length | 5 epochs (~237.3k steps at effective batch 128) | 15 epochs = 32,544 steps |
| Checkpoint interval | every 5,000 steps, 20 kept | every 2,170 steps, 15 kept |
| Video LoRA | q/k/v/o, rank 16, alpha 16 | q/k/v/o, rank 16, alpha 16 |
| KV codec pool grid | 6×10 (60 planning tokens) | 7×8 (56 planning tokens) |
| Edge prefix | 3 views × 5 tokens | 2 views × 5 tokens |
| Delay window during training | `max_delay_steps: 20` | `max_delay_steps: 20` |
| Stale-loss lambda / warmup | 0.5 / auto (half of the run) | 0.5 / auto (16,272 steps) |

Released checkpoints: RoboTwin `step_158206` (~3.3 epochs at effective batch 128), LIBERO
`step_032544` (end of the cosine schedule).

## Data

Training consumes LeRobot-format datasets:

- `./data/robotwin2.0` — 27,500 episodes, three 240×320 cameras, 14-d action/state, 50 fps. The
  cloud path consumes a 384×320 fused frame (top camera over the two wrist views); the edge path
  keeps the three separate views.
- `./data/libero/{libero_spatial,libero_object,libero_goal,libero_10}_no_noops_lerobot` — the four
  no-noops suites, two cameras, 7-d action, 8-d state.

`CloudEdgeRobotVideoDataset` builds the stale window itself: `num_frames` is derived as
`ceil((max_delay_steps + action_horizon) / 4) * 4 + 1`, so a change to the delay range needs no
manual frame-count edit.

Language conditioning uses precomputed T5 embeddings:

```bash
python scripts/precompute_text_embeds.py \
  --cache-dir data/text_embeds/libero        # see --help for the model-id and shard flags
```

The configs point at `data/text_embeds/{libero,robotwin}`. Evaluation does not use the cache: the
eval configs set `model.load_text_encoder: true` so prompts are encoded in process.

## Initialization

`model.mot_pretrained_path` selects the frozen video expert (the released Fast-WAM unconditional
weight) and `model.action_dit_pretrained_path` the ActionDiT head. Both are staged under `assets/`
by the checkpoint download (`docs/checkpoints.md`). Omitting `mot_pretrained_path` silently falls
back to vanilla Wan and produces a model that is not what the recipes describe.

## Launching

```bash
# LIBERO, 8 GPUs
bash scripts/train_zero1.sh 8 task=libero_all_leapbotce_codec_lora seed=42

# RoboTwin, 8 GPUs
bash scripts/train_zero1.sh 8 task=robotwin_all_leapbotce_codec_lora seed=42
```

`train_zero1.sh` wraps `accelerate launch` with a DeepSpeed ZeRO-1 config
(`scripts/accelerate_configs/accelerate_zero1_ds.yaml`); `train_zero2.sh` selects ZeRO-2. Runs land
in `${FASTWAM_RUNS_ROOT:-./runs}/<task>/<timestamp>`. Any hydra key can be overridden on the command
line, for example:

```bash
bash scripts/train_zero1.sh 4 task=libero_all_leapbotce_codec_lora \
  batch_size=32 gradient_accumulation_steps=1 seed=42
```

Hardware notes: the effective batch above is what the recipes assume; keep
`per_gpu_batch × gpus × accumulation = 128`. The 5B video expert is frozen and runs under bf16, so
the memory profile is dominated by activations, not optimizer state.

## Checkpointing

`LeapBotCE.save_checkpoint` writes a **delta**: only the trainable modules plus `leapbotce_meta`
(edge-vision mode, `use_cloud_cache`, codec settings). A resumable training state is written
separately and is much larger; the released artifacts are the deltas only. `load_checkpoint`
validates `leapbotce_meta` against the runtime config and raises on a mode mismatch.
