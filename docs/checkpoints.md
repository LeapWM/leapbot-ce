# Checkpoints

Two Hugging Face repositories, one per benchmark. Each is self-contained apart from the two public
Wan2.2 artifacts, which are pulled from the Hub cache on first use.

| Benchmark | Repository | Total size |
|---|---|---|
| RoboTwin 2.0 | [`DaojiePENG/leapbot-ce-robotwin2`](https://huggingface.co/DaojiePENG/leapbot-ce-robotwin2) | 16,538,502,894 B |
| LIBERO | [`DaojiePENG/leapbot-ce-libero`](https://huggingface.co/DaojiePENG/leapbot-ce-libero) | 16,538,299,093 B |

```bash
hf download DaojiePENG/leapbot-ce-robotwin2 --local-dir assets
# or
hf download DaojiePENG/leapbot-ce-libero --local-dir assets
```

Downloading into `assets/` matches every path in `configs/`.

## File inventory

### `leapbot-ce-robotwin2`

| File | Bytes | SHA-256 |
|---|---|---|
| `weights/step_158206.pt` | 2,083,010,885 | `efa09cad1ec57f8ac6b7c19129fbb2f12563aff38379cdf21aa092a2a8e22709` |
| `base/robotwin_uncond_3cam_384.pt` | 12,041,813,092 | `776475b22566a791854ecf31cf3b50f25e7d8d94c343132ec16eb94994aa9e63` |
| `base/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt` | 2,042,025,883 | `7bd65e1986accaaf2e8dd5e59b5e98ef348d7c2f1d88ab2df010eb954a441445` |
| `base/siglip-base/model.safetensors` | 371,552,000 | `71aba9be4edd226bcf932f0b0aa91a720d133afbe9e1e698d6aa9e233982ad37` |
| `config.yaml` | 5,720 | — |
| `dataset_stats.json` | 88,715 | — |
| `README.md` | 5,460 | — |

### `leapbot-ce-libero`

| File | Bytes | SHA-256 |
|---|---|---|
| `weights/step_032544.pt` | 2,082,933,061 | `8f56ad190b230421cbd43d60f2cefae3d46c25b42ec63c036e65a401f2075bf1` |
| `base/libero_uncond_2cam224.pt` | 12,041,735,140 | `1000437cfcf55c000094f79a2600634c502bcb5b492476b94bf8509883a49579` |
| `base/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt` | 2,042,025,883 | `7bd65e1986accaaf2e8dd5e59b5e98ef348d7c2f1d88ab2df010eb954a441445` |
| `base/siglip-base/model.safetensors` | 371,552,000 | `71aba9be4edd226bcf932f0b0aa91a720d133afbe9e1e698d6aa9e233982ad37` |
| `config.yaml` | 5,950 | — |
| `dataset_stats.json` | 40,939 | — |
| `README.md` | — | — |

`ActionDiT_..._1024hdim.pt` and `base/siglip-base/model.safetensors` are byte-identical across the
two repositories.

These are the LFS object digests, i.e. SHA-256 of the file content; `hf` verifies them on download.
To check a local copy independently:

```bash
sha256sum assets/weights/step_158206.pt
```

## What a checkpoint contains

`weights/step_*.pt` is a **delta** — trainable parameters plus a `leapbotce_meta` block, nothing
frozen:

| Key | Module |
|---|---|
| `action_expert` | ActionDiT action expert |
| `edge_vision_projector` | SigLIP patch-token → 3072-d projector |
| `proprio_encoder` | Proprioception encoder |
| `cloud_kv_codec` | `CloudPlanningCodec` (pooling softmax, bottleneck, per-layer `scale_k` / `scale_v`) |
| `video_lora` | Wan2.2 attention LoRA, rank 16 (one state dict per video block) |
| `leapbotce_meta` | edge-vision mode, `use_cloud_cache`, `cloud_cache_mode`, `paired_age_mode`, stale-loss settings, codec config, LoRA rank |
| `step`, `method`, `torch_dtype` | Bookkeeping scalars |

There is no `cloud_kv_adapter` key: the optional adapter is only serialized when
`cloudedge.kv_adapter.enabled` is true, and both released recipes keep it off. An optimizer state
is also absent from the released files (they are inference artifacts, not resumable states).

The frozen Wan2.2 video expert, the ActionDiT base and SigLIP are not serialized.

## Loading requirements

Because the checkpoints are deltas, loading a raw Wan2.2 weight in place of the Fast-WAM base
silently produces a different model. Two settings must match:

- `model.mot_pretrained_path` → `base/{robotwin_uncond_3cam_384,libero_uncond_2cam224}.pt`
  (released Fast-WAM unconditional weight; in the task configs).
- `EVALUATION.skip_dit_load_from_pretrain: false` (in `configs/sim_libero.yaml` and
  `configs/sim_robotwin_leapbotce.yaml`). Setting it to `true` skips loading the frozen expert and
  evaluates against a randomly initialised video backbone.

The Wan2.2 backbone and VAE tokenizer are resolved by name from the Hub (`Wan-AI/Wan2.2-TI2V-5B`,
`Wan-AI/Wan2.1-T2V-1.3B`) through the standard cache, so an online first run is required unless the
snapshots are already cached.

`load_checkpoint` also validates `leapbotce_meta` against the runtime config (edge-vision mode,
pool grid, `use_kv_decoder`) and raises on a mismatch rather than loading a partially compatible
state.

## `config.yaml` in the repositories

Each repo carries the exact resolved config of its training run. It is a reference, not something
the in-tree Hydra configs read: use `configs/task/*.yaml` for evaluation and training, and compare
against `assets/config.yaml` when you need to confirm a hyperparameter.
