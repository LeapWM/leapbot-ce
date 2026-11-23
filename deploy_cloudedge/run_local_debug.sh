#!/usr/bin/env bash
# LeapBot-CE two-service demo on a single host with two GPUs.
#
# The cloud stage (Wan video expert + codec) runs on $CLOUD_GPU, the edge
# stage (ActionDiT + SigLIP) on $EDGE_GPU, and the bench client drives both
# over HTTP on the loopback interface.  This is a smoke test of the deployed
# code paths, not a latency measurement: on one host the two legs share a
# clock and no network is traversed.  For measurements, run the two servers
# on separate machines and point --cloud / --edge at them.
#
# Env knobs: CLOUD_GPU / EDGE_GPU / CLOUD_PORT / EDGE_PORT / N_REPLANS /
# WARMUP / CKPT / STATS / PYTHON / EXTRA_BENCH_ARGS.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"
CKPT="${CKPT:-${REPO_ROOT}/assets/weights/step_032544.pt}"
STATS="${STATS:-${REPO_ROOT}/assets/dataset_stats.json}"
CLOUD_GPU="${CLOUD_GPU:-0}"
EDGE_GPU="${EDGE_GPU:-1}"
CLOUD_PORT="${CLOUD_PORT:-8600}"
EDGE_PORT="${EDGE_PORT:-8601}"
N_REPLANS="${N_REPLANS:-20}"
WARMUP="${WARMUP:-3}"
OUT="${OUT:-${REPO_ROOT}/deploy_cloudedge/results/local_debug.json}"

if [[ ! -f "${CKPT}" || ! -f "${STATS}" ]]; then
  echo "missing checkpoint assets; run: hf download DaojiePENG/leapbot-ce-libero --local-dir ${REPO_ROOT}/assets" >&2
  exit 1
fi

cd "${REPO_ROOT}/deploy_cloudedge"
mkdir -p results logs

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

cleanup() {
  [[ -n "${CLOUD_PID:-}" ]] && kill "${CLOUD_PID}" 2>/dev/null || true
  [[ -n "${EDGE_PID:-}" ]] && kill "${EDGE_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "[launch] cloud stage -> GPU ${CLOUD_GPU}, port ${CLOUD_PORT}"
CUDA_VISIBLE_DEVICES="${CLOUD_GPU}" "${PY}" cloud_server.py \
  --port "${CLOUD_PORT}" --ckpt "${CKPT}" --stats "${STATS}" \
  > "logs/cloud_${CLOUD_GPU}.log" 2>&1 &
CLOUD_PID=$!

echo "[launch] edge stage  -> GPU ${EDGE_GPU}, port ${EDGE_PORT}"
CUDA_VISIBLE_DEVICES="${EDGE_GPU}" "${PY}" edge_server.py \
  --port "${EDGE_PORT}" --ckpt "${CKPT}" --stats "${STATS}" \
  > "logs/edge_${EDGE_GPU}.log" 2>&1 &
EDGE_PID=$!

wait_http() {
  local url="$1" name="$2" i=0
  until "${PY}" - "$url" <<'PYEOF' >/dev/null 2>&1
import sys, requests
requests.get(sys.argv[1], timeout=5).raise_for_status()
PYEOF
  do
    i=$((i + 1))
    if (( i > 240 )); then
      echo "[launch] ${name} did not become healthy in 20 min; see logs/" >&2
      exit 1
    fi
    sleep 5
  done
}

wait_http "http://127.0.0.1:${CLOUD_PORT}/health" "cloud"
echo "[launch] cloud healthy"
wait_http "http://127.0.0.1:${EDGE_PORT}/health" "edge"
echo "[launch] edge healthy"

"${PY}" bench_client.py \
  --cloud "http://127.0.0.1:${CLOUD_PORT}" \
  --edge "http://127.0.0.1:${EDGE_PORT}" \
  --n "${N_REPLANS}" --warmup "${WARMUP}" \
  --tag local_debug --out "${OUT}" \
  ${EXTRA_BENCH_ARGS:-}
