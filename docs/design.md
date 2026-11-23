# Architecture

LeapBot-CE splits a video-world-model policy into a cloud stage and an edge stage with a single
narrow interface between them.

![Architecture](figures/architecture.png)

*(a) Deployment: the cloud compresses one Wan prefill into planning tokens; the edge reconstructs
K/V from them and mixes this with fresh view tokens and action tokens. (b) Paired-age training: the
same episode's fresh and stale cloud payloads are both paired with the current observations and
action target.*

```
delayed observation ──► frozen Wan2.2 TI2V-5B video expert ──► KV codec ──► z  (0.34 MB, bf16)
      (cloud, age k)                                                          │
                                                                              ▼  network
current frames ──► frozen SigLIP-Base ──► EdgePrefixProjector ──┐        (planning z)
current proprioception ─────────────────────────────────────────┤             │
language ───────────────────────────────────────────────────────┴──► ActionDiT ──► 32-action chunk
                                                                     (edge)
```

## Cloud stage

The cloud runs the frozen 5B video expert once per replan on the **aged** observation and produces a
per-layer video KV cache (30 layers). Shipping that cache costs 36.1 MB per replan, so a
`CloudPlanningCodec` reduces it before transmission:

1. **Spatial pooling.** The value-cache stack is average-pooled on the video token grid to
   `pool_grid`: 7×8 = 56 planning tokens on LIBERO, 6×10 = 60 on RoboTwin.
2. **Depth mixing.** A learnable softmax mixes the 30 layers into one 3072-d feature per token.
3. **Bottleneck.** An MLP projects 3072 → 1024 → 3072, giving the payload `z`.

`z` is broadcast back to all 30 layers with learned per-layer `scale_k` / `scale_v`. With
`kv_codec.use_kv_decoder: false` (the released checkpoints) the same vector serves as key and value;
with `true`, low-rank projections decouple addressing from content while the transmitted bytes stay
`z`. Payload size is 56 × 3072 × 2 B = **344 KB** bf16 on LIBERO (369 KB on RoboTwin), a 105×
reduction against the 36.1 MB raw cache.

An optional `cloud_kv_adapter` (zero-initialised low-rank residual) can adapt the interface; it is
disabled in the released checkpoints.

## Edge stage

The edge never sees a stale frame:

- A frozen SigLIP-Base (`vit_base_patch16_siglip_224`) encodes each current view. In `select` mode,
  5 patch tokens per view are chosen by cosine similarity to the mean patch feature (the encoder
  exposes no CLS token) and projected to 3072-d by `EdgePrefixProjector`; LIBERO contributes 10
  tokens, RoboTwin 15. `selection: grid` picks uniformly spaced patches instead.
- Proprioception goes through a small encoder and joins the language context.
- ActionDiT denoises a 32-action chunk in 10 steps. Every self-attention layer concatenates
  `[cloud z, edge prefix, action tokens]` in that order, so the cloud representation and the fresh
  edge evidence share one attention block.

## What trains

| Component | State in the released recipes |
|---|---|
| Wan2.2 video expert | frozen |
| SigLIP-Base | frozen |
| Video LoRA (q/k/v/o, rank 16) | trained |
| KV codec (pooling softmax, bottleneck, per-layer scales) | trained |
| Edge prefix projector | trained |
| Proprio encoder | trained |
| ActionDiT action expert | trained |

Because the frozen experts are not serialized, a checkpoint is a **delta**; inference rebuilds them
from `model.mot_pretrained_path` (the Fast-WAM unconditional base) and the Wan2.2 Hub snapshot.

## Why the split survives delay

The cloud path is a slow, high-capacity planner whose input may be k steps old; the edge path is
cheap and always current. Delay degrades the cloud representation, but the action expert still
conditions on fresh visual evidence and fresh proprioception, and the stale-loss term in training
(`cloudedge.stale_loss_lambda_max`, ramped over the first half of training) explicitly teaches the
action head to operate on a stale planning vector.

## Source map

| Path | Contents |
|---|---|
| `src/fastwam/models/wan22/leapbotce.py` | `LeapBotCE` model: two-stage API, delay bookkeeping, checkpoint save/load |
| `src/fastwam/models/wan22/cloud_kv_adapter.py` | `CloudPlanningCodec`, optional KV adapter |
| `src/fastwam/models/wan22/action_dit.py` | ActionDiT attention stack and action head |
| `src/fastwam/models/wan22/mot.py` | Mixture-of-transformers wrapper around the Wan video expert |
| `src/fastwam/models/wan22/video_lora.py` | LoRA injection for the video expert |
| `src/fastwam/models/wan22/leapbotce_edge_train_factory.py` | Hydra target that assembles the training model |
| `experiments/robotwin/leapbotce_policy/deploy_policy.py` | RoboTwin policy adapter, delay ring buffer |
| `experiments/libero/eval_libero_cloudedge.py` | LIBERO evaluation with the cloud/edge split |
