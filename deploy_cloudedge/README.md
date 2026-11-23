# Cloud/edge deployment

The two stages of LeapBot-CE run as separate HTTP services that exchange one object per replan:
the planning payload `z` (56 × 3072 bf16 = 0.34 MB on LIBERO). Everything else — camera frames,
proprioception, action chunks — stays on its own side of the link.

```
edge (robot)                                  cloud
┌───────────────────────────────┐   LBC1    ┌────────────────────────────────┐
│ SigLIP-Base on fresh views    │  z 0.34MB │ frozen Wan2.2 5B video expert  │
│ 1.02B action expert           │ ◄──────── │ planning-token codec           │
│ proprio encoder, control loop │  per      │ VAE + one prefill per replan   │
└───────────────────────────────┘  replan   └────────────────────────────────┘
        ↑ current frame + proprio (uplink)      ↑ aged observation (age = latency)
```

## Services

| File | Role |
|---|---|
| `cloud_server.py` | Receives the aged composite frame + proprio, runs VAE encode → one Wan prefill → `CloudPlanningCodec`, returns `z`. Sub-step timings are measured with CUDA events and returned in the response header. |
| `edge_server.py` | `/payload` rebuilds the 30-layer K/V from `z` using the checkpoint's per-layer scales (zero transmission cost). `/step` denoises a 32-action chunk from the latest payload plus the current views and proprio. `/infer_action_edge` fuses both into one round trip. |
| `protocol.py` | `LBC1` framing: 4-byte magic, 4-byte little-endian JSON header length, JSON header, then raw tensor buffers. bf16 bytes cross the wire without base64 inflation. |
| `server_common.py` | Model construction, weight stripping per role, prompt caching, image composition, boot self-test helpers. |
| `bench_client.py` | Client-clock benchmark: `--stage {full,cloud,payload,edge}`, `--schedule {serial,pipeline}`, `--raw` to relay the full K/V cache for comparison. |
| `transport_probe_server.py`, `link_probe_client.py` | Model-free HTTP transaction probe (synthetic bodies of a chosen size). Measures communication overhead only. |
| `bw_sweep.py` | Payload-size study on a trained codec: zero-shot variants via `pool_grid` re-pooling and `payload_dtype=int8` per-token symmetric quantisation, with the scale inlined in the frame header. |
| `resource_monitor.py`, `analyze_resource_monitors.py` | Host/GPU sampling alongside a run, and aggregation. |
| `performance_model.py` | Exports local, trusted `--cloud-artifact` / `--edge-artifact` snapshots so each host only builds its own half of the model. |
| `analyze_testbed.py`, `benchmark_matrix.py` | Aggregation of test-bed JSON and the matrix driver. |

## Quick start (one host, two GPUs)

```bash
hf download DaojiePENG/leapbot-ce-libero --local-dir ../assets
bash run_local_debug.sh                     # cloud GPU 0 :8600, edge GPU 1 :8601, 20 replans
```

Logs land in `logs/`, the result JSON in `results/local_debug.json`. On a single host the loopback
legs share a clock and no real network is crossed, so these numbers validate the code path only —
they are not latency measurements.

Two hosts:

```bash
# cloud host
python cloud_server.py --port 8600 --ckpt ../assets/weights/step_032544.pt \
                       --stats ../assets/dataset_stats.json
# edge host
python edge_server.py  --port 8601 --ckpt ../assets/weights/step_032544.pt \
                       --stats ../assets/dataset_stats.json
# client, ideally on the edge host
python bench_client.py --cloud http://<cloud-ip>:8600 --edge http://127.0.0.1:8601 \
                       --n 50 --warmup 5 --out results/testbed.json
```

`--primary` / `--wrist` take the two camera frames; without them the client uses fixed random RGB
with a warning, which keeps the harness runnable but says nothing about policy behaviour.

The RoboTwin checkpoint is used the same way with `--task robotwin_all_leapbotce_codec_lora
--ckpt ../assets/weights/step_158206.pt --mot-pretrained ../assets/base/robotwin_uncond_3cam_384.pt`
and a RoboTwin `dataset_stats.json`.

## Boot self-test

`cloud_server.py` starts on the full model, checks that the split path
(`encode_cloud` + `infer_action_edge`) matches the single-process reference to `max|diff| ≤ 1e-2`,
and only then frees the edge-side weights. A failing self-test aborts the boot rather than serving a
different computation from the one the evaluation code performs. `--skip-self-test` exists for
repeat launches on a verified environment.

## Call sequence

```python
# once per task: T5 context, cached on both sides
ctx = POST cloud/encode_prompt {prompt}
POST edge/session {context}

# every replan
z = POST cloud/encode_cloud       # aged frame + proprio (age = network latency)
POST edge/payload                 # rebuild K/V on arrival
a = POST edge/step                # current views + proprio -> 32 x 7 actions, execute
```

Splitting `/payload` from `/step` separates the `z` leg from edge compute for measurement. A
production loop can use the fused `edge/infer_action_edge` endpoint and save one RTT.

## Measuring

- All request and replan durations come from the **client's** `perf_counter`. Server CUDA events
  are compute attribution only. Monotonic clocks of different hosts are never subtracted, and NTP
  synchronisation does not make them comparable.
- `cloud_uplink_ms`, `edge_uplink_ms` and `z_transfer_ms` are retired: they subtracted clocks across
  hosts or bundled installation into a "transfer" figure. They are reported as `null`.
- The split protocol relays `z` cloud → client → edge, so the payload crosses two HTTP legs; the
  fused endpoint crosses one. State which one a number came from.
- Capacity is successful chunks per measured batch elapsed; warmup and one-time prompt/session
  setup are excluded. The client drives one stream and does not sweep concurrency for saturation.
- `--schedule pipeline` allows one cloud lookahead while edge calls stay serial; this raises
  throughput and also queues the next cloud request, so per-replan latency is not comparable
  between schedules.

## Dependencies

Beyond the package itself, the services need `fastapi`, `uvicorn` and `requests`:

```bash
pip install -e ".[deploy]"
```

The edge service fits a 16 GB-class GPU once the cloud-side weights are stripped. On ARM (e.g. a
Jetson AGX Orin) use an aarch64 PyTorch wheel matching the device's JetPack; x86_64 and aarch64
CUDA binaries are not interchangeable.

## Artifacts

`--cloud-artifact` and `--edge-artifact` accept **locally exported** snapshots produced by
`performance_model.py`. They contain pickled policy objects and must never be loaded from an
untrusted source.
