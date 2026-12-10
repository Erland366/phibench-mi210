#!/usr/bin/env bash
# final_score.sh RUN_OUT TASK_DIR GPU : the end-of-session score of one solver run.
#   Runs after the row's model server has stopped (submit_row.sh orders it after the server job). Under the node's
#   GPU lock (K2_GPU_LOCK, flock -x -n): waits for the node to be quiet (QUIET=gpu: every GPU idle; QUIET=cpu:
#   no process above 10% CPU and all together at most 50%, 3 checks 60 s apart), auto-finalizes if the solver submitted but did not finalize,
#   runs tests/test.sh (candidate mode) in the solver's own sandbox, checks the node is still quiet, and copies the
#   sandbox's /logs to RUN_OUT/logs. GPU state is recorded in final/gpu-before.txt and final/gpu-after.txt. A run that finds the node busy afterwards is renamed final-busy, not counted.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
OUT=$(realpath "$1") TASK=$(realpath "$2") GPU=$3
hold_lock "$0" "$@"
SANDBOX=$(python3 -I -c 'import json,sys;print(json.load(open(sys.argv[1]))["sandbox"])' "$OUT/agent_result.json")
HOST_TMP=$(dirname "$SANDBOX")/container-tmp
[ -d "$SANDBOX" ] || { echo "no sandbox $SANDBOX" >&2; exit 2; }
[ ! -e "$OUT/final" ] || { echo "$OUT/final exists" >&2; exit 4; }

# 1. the node must be quiet (the server job has already stopped and freed its GPUs)
wait_quiet
b=$(busy); [ -z "$b" ] || { echo "node busy before the final score: $b" >&2; exit 3; }

mkdir -p "$OUT/final/verifier"
run() { apptainer exec --fakeroot --contain --pid --cleanenv --no-home --bind /dev/kfd --bind /dev/dri \
          --bind "$HOST_TMP:/tmp" --env HIP_VISIBLE_DEVICES="$GPU" --pwd /app/repo "$@"; }

# 2. the harness's auto-finalize: at least one submission and no finalize record yet
count=$(run --writable "$SANDBOX" bash -c 'cat /logs/loop/count 2>/dev/null || echo 0' | tr -dc 0-9)
finalized=$(run --writable "$SANDBOX" bash -c 'ls /logs/loop/finalize*.json 2>/dev/null | head -1')
echo "submissions ${count:-0}; finalize record: ${finalized:-none}" | tee "$OUT/final/finalize.txt"
if [ "${count:-0}" -ge 1 ] && [ -z "$finalized" ]; then
  run --writable "$SANDBOX" bash /opt/loop/submit.sh --finalize --reason "auto-finalize at session end" \
    >> "$OUT/final/finalize.txt" 2>&1
fi

# 3. the verifier, in the solver's sandbox, tests/ read-only
# The image has no /tests (its Dockerfile checks that), and --writable cannot create a bind target: make the empty
# directory now, as the upstream harness creates /tests only after the agent ends.
run --writable "$SANDBOX" mkdir -p /tests
gpu_snapshot "$OUT/final/gpu-before.txt"
date -u +%FT%TZ > "$OUT/final/started"
set +e
run --writable --bind "$TASK/tests:/tests:ro" --env KERNELBENCH_VERIFY_MODE=candidate \
  "$SANDBOX" /app/entrypoint.sh bash /tests/test.sh > "$OUT/final/console.log" 2>&1
code=$?
set -e
date -u +%FT%TZ > "$OUT/final/finished"; echo $code > "$OUT/final/exit"; gpu_snapshot "$OUT/final/gpu-after.txt"
run --writable "$SANDBOX" bash -c 'tar -C / -cf - logs' | tar -C "$OUT" -xf -
cp "$OUT/logs/verifier/reward.json" "$OUT/final/verifier/" 2>/dev/null || true
b=$(busy); [ -z "$b" ] || { mv "$OUT/final" "$OUT/final-busy"; echo "node busy after the final score: $b; not counted" >&2; exit 5; }
python3 -I -c 'import json,sys; r=json.load(open(sys.argv[1])); print("final exit", sys.argv[2], "speedup", r.get("speedup"), "reward", r.get("reward"), "hard fails", r.get("hard_fail_reasons"))' "$OUT/final/verifier/reward.json" "$code"
