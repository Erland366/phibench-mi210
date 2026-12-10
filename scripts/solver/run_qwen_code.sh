#!/usr/bin/env bash
# run_qwen_code.sh SIF TASK_DIR OUT GPU [WALL_S] : one Qwen Code solver run in a writable sandbox of the task image.
#   Node: /opt/agent/node-v26.12.1-rpath, a copy of node-v26.12.1 with rpath /opt/agent/lib-bookworm (Debian bookworm libatomic.so.1):
#   slim task images have no libatomic (2026-11-25). Only node loads it; LD_LIBRARY_PATH is not set.
#   Qwen Code 0.28.4 and Node.js 26.12.1 (24.11.1 failed: DOMException on the first API call) are mounted read-only at /opt/agent; the model is the local vLLM server
#   (OpenAI-compatible, 127.0.0.1:8000, model qwen3.8-27b). The sandbox is kept for scripts/solver/final_score.sh.
#   Records: OUT/stream.jsonl (Qwen Code's stream-json output), and in the sandbox /logs/agent/ (chat recording,
#   raw OpenAI request/response logs with the thinking), copied to OUT/logs by final_score.sh.
#   GPU: the HIP device the task may use, or -1 for a CPU-lane task. PORT: the model server's port (default 8000;
#   submit_row.sh reads it from the server's ready file).
#   Test knobs (not for scored runs): CONTEXT_WINDOW (default 131072), PROMPT_FILE (default: the task prompt).
set -euo pipefail
source "$(dirname "$0")/lib.sh"
SIF=$(realpath "$1") TASK=$(realpath "$2") OUT=$3 GPU=$4 WALL=${5:-14400} PORT=${PORT:-8000}
ROOT=$SCRATCH/sandboxes/$(basename "$OUT")
[ ! -e "$OUT" ] || { echo "$OUT exists" >&2; exit 4; }
[ ! -e "$ROOT" ] || { echo "$ROOT exists" >&2; exit 4; }
mkdir -p "$OUT" "$ROOT/container-tmp"; OUT=$(realpath "$OUT")
apptainer build --sandbox "$ROOT/sandbox" "$SIF" > "$OUT/sandbox-build.log" 2>&1
mkdir "$ROOT/sandbox/opt/agent"   # bind target; --writable cannot create it

# Settings: context window of the server, auto-compaction at Qwen Code's default (85%), no telemetry, no update
# checks, no web tools (the task allows no internet), raw API logging on.
# Apptainer passes the host's proxy variables through even with --cleanenv; they are unset below (Qwen Code failed
# through the proxy, and without it the container has no route to the internet, as the task requires).
H=$ROOT/sandbox/logs/agent/home
mkdir -p "$H/.qwen"
cat > "$H/.qwen/settings.json" <<JSON
{
  "general": {"enableAutoUpdate": false, "chatRecording": true},
  "privacy": {"usageStatisticsEnabled": false},
  "telemetry": {"enabled": false},
  "model": {
    "generationConfig": {"contextWindowSize": ${CONTEXT_WINDOW:-131072}, "timeout": 3600000},
    "enableOpenAILogging": true,
    "openAILoggingDir": "/logs/agent/openai"
  },
  "tools": {"exclude": ["web_search", "web_fetch", "image_gen"]}
}
JSON
cp "$H/.qwen/settings.json" "$OUT/settings.json"

PROMPT="$(cat "$TASK/instruction.md")

---

Note on your shell tool: a command runs for at most 2 minutes unless you give it a longer timeout (up to 10 minutes).
\`bash /opt/loop/submit.sh\` takes about 5 minutes."
[ -z "${PROMPT_FILE:-}" ] || PROMPT="$(cat "$PROMPT_FILE")"
printf '%s\n' "$PROMPT" > "$OUT/prompt.txt"

printf '{"sandbox": "%s"}\n' "$ROOT/sandbox" > "$OUT/agent_result.json"
date -u +%FT%TZ > "$OUT/started"
set +e
timeout --signal=INT --kill-after=60 "$WALL" \
  apptainer exec --fakeroot --contain --pid --cleanenv --no-home \
    --bind /dev/kfd --bind /dev/dri --bind "$ROOT/container-tmp:/tmp" --bind "$AGENTS:/opt/agent:ro" \
    --env QWEN_HOME=/logs/agent/home/.qwen --env HIP_VISIBLE_DEVICES="$GPU" \
    --env OPENAI_API_KEY=local --env OPENAI_BASE_URL=http://127.0.0.1:$PORT/v1 --env OPENAI_MODEL=qwen3.8-27b \
    --pwd /app/repo --writable "$ROOT/sandbox" \
    "${unset_proxy[@]}" \
    /opt/agent/node-v26.12.1-rpath/bin/node /opt/agent/qwen-code/node_modules/@qwen-code/qwen-code/cli-entry.js \
      --yolo --auth-type openai --output-format stream-json "$PROMPT" \
  > "$OUT/stream.jsonl" 2> "$OUT/stderr.log"
code=$?
set -e
date -u +%FT%TZ > "$OUT/finished"
printf '{"sandbox": "%s", "exit_code": %d, "wall_limit_s": %d}\n' "$ROOT/sandbox" "$code" "$WALL" > "$OUT/agent_result.json"
echo "qwen-code exit $code"
