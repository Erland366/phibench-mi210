#!/usr/bin/env bash
# serve_qwen.sh RUN_DIR [PORT] : a pool job that serves Qwen3.8-27B (text only) with vLLM 0.32.0 until told to stop.
#   GPUs: the job's own, from HIP_VISIBLE_DEVICES (pool.sh sets it; submit with --gpus 4); tensor-parallel size = their
#   count. Never a fixed list.
#   Protocol with the other jobs of a row (scripts/solver/submit_row.sh):
#     RUN_DIR/server.ready  written once /v1/models answers; solver jobs wait for it (pool.sh --after <path>)
#     RUN_DIR/server.stop   written by the row's stop job; the server then shuts down and this job ends
#   server.ready is removed on every exit, so a later job cannot start against a dead server.
#   TRITON_ATTN: the default ROCM_ATTN decodes at 5 tok/s at 50k context on MI210, TRITON_ATTN at 41 (2026-11-24).
#   Extra vLLM arguments: VLLM_EXTRA_ARGS. The server answers OpenAI-style requests on 127.0.0.1:PORT/v1 as model
#   "qwen3.8-27b". PORT default: 8000 + the first GPU index, so two runners on one node do not collide; the port
#   is written into server.ready.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
RUN=$1
GPUS=${HIP_VISIBLE_DEVICES:?run this as a pool job: HIP_VISIBLE_DEVICES names its GPUs}
PORT=${2:-$((8000 + ${GPUS%%,*}))}
SIF=$SOLVER_HOME/images/vllm-openai-rocm-v0.32.0.sif
MODEL=$SOLVER_HOME/models/Qwen3.8-27B
CACHE=$SOLVER_HOME/cache/vllm-serve
TP=$(awk -F, '{print NF}' <<<"$GPUS")
TMPD=$SCRATCH/vllm-tmp-$PORT
mkdir -p "$RUN" "$CACHE" "$TMPD"
RUN=$(realpath "$RUN")
[ ! -e "$RUN/server.stop" ] || { echo "error: $RUN/server.stop exists from an earlier run; remove it first" >&2; exit 4; }
LOG=$RUN/server.log
rm -f "$RUN/server.ready"

apptainer exec --containall --cleanenv --no-home \
  --bind /dev/kfd --bind /dev/dri --bind "$MODEL:/models/Qwen3.8-27B:ro" --bind "$CACHE:/cache" --bind "$TMPD:/tmp" --bind /dev/shm --pwd / \
  --env HIP_VISIBLE_DEVICES="$GPUS" --env HOME=/cache --env HF_HUB_OFFLINE=1 --env VLLM_NO_USAGE_STATS=1 --env DO_NOT_TRACK=1 \
  --env TRITON_CACHE_DIR=/cache/triton --env VLLM_CACHE_ROOT=/cache/vllm \
  "$SIF" vllm serve /models/Qwen3.8-27B --served-model-name qwen3.8-27b \
    --host 127.0.0.1 --port "$PORT" --tensor-parallel-size "$TP" \
    --language-model-only --max-model-len 131072 --gpu-memory-utilization 0.90 \
    --reasoning-parser qwen3 --attention-backend TRITON_ATTN \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder ${VLLM_EXTRA_ARGS:-} > "$LOG" 2>&1 &
SPID=$!
stop_server() {
  rm -f "$RUN/server.ready"
  if kill -0 "$SPID" 2>/dev/null; then
    kill -INT "$SPID"
    for _ in $(seq 1 120); do kill -0 "$SPID" 2>/dev/null || break; sleep 2; done
    kill -0 "$SPID" 2>/dev/null && { echo "error: server $SPID did not stop in 240 s; killing it" >&2; kill -KILL "$SPID"; }
  fi; }
trap stop_server EXIT
ts "server pid $SPID on GPUs $GPUS, log $LOG"

up() { curl -s --noproxy '*' -m 5 "http://127.0.0.1:$PORT/v1/models" | grep -q qwen3.8-27b; }
for _ in $(seq 1 180); do
  up && break
  kill -0 "$SPID" 2>/dev/null || { echo "error: server died while starting, see $LOG" >&2; exit 3; }
  sleep 10
done
up || { echo "error: server not ready after 30 min, see $LOG" >&2; exit 3; }
echo "$PORT" > "$RUN/server.ready"
ts "server ready"

while [ ! -e "$RUN/server.stop" ]; do
  kill -0 "$SPID" 2>/dev/null || { echo "error: server died while serving, see $LOG" >&2; exit 3; }
  sleep 10
done
ts "stop file seen; stopping the server"
