#!/usr/bin/env bash
# score_cpu_once.sh SIF TASK_DIR MODE OUT : one verifier run of a CPU-lane task in a fresh Apptainer container.
#   MODE: noop | negative | oracle | solve. Holds the node's GPU lock (K2_GPU_LOCK) for the run.
#   The node must be quiet before and after (lib.sh busy_cpu: no process above 10% CPU and all together at most 50%
#   over a 5 s window, Claude Code sessions excepted). GPU state is recorded in OUT/gpu-before.txt and gpu-after.txt.
#   A run that finds the node busy afterwards is renamed OUT-busy and not counted.
#   PATCH_SUBDIR (optional): the package subdirectory that holds oracle.patch / negative.patch (e.g. tests), mounted at /patches.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
hold_lock "$0" "$@"
SIF=$(realpath "$1") TASK=$(realpath "$2") MODE=$3 OUT=$4
b=$(busy_cpu); [ -z "$b" ] || { echo "node busy before run: $b" >&2; exit 3; }
[ ! -e "$OUT" ] || { echo "$OUT exists" >&2; exit 4; }
mkdir -p "$OUT/verifier"; OUT=$(realpath "$OUT")
args=(--env "KERNELBENCH_VERIFY_MODE=$MODE" --bind "$TASK/tests:/tests:ro")
cmd=(/app/entrypoint.sh bash /tests/test.sh)
case $MODE in
  noop) ;;
  oracle)   args+=(--env KERNELBENCH_ORACLE_PATCH=/patches/oracle.patch --bind "$TASK${PATCH_SUBDIR:+/$PATCH_SUBDIR}:/patches:ro");;
  negative) args+=(--env KERNELBENCH_NEGATIVE_PATCH=/patches/negative.patch --bind "$TASK${PATCH_SUBDIR:+/$PATCH_SUBDIR}:/patches:ro");;
  solve)    args=(--env KERNELBENCH_VERIFY_MODE=candidate --bind "$TASK/tests:/tests:ro" --bind "$TASK:/task:ro")
            cmd=(/app/entrypoint.sh bash -c 'bash /task/solution/solve.sh && bash /tests/test.sh');;
  *) echo "mode $MODE not supported" >&2; exit 2;;
esac
uptime > "$OUT/load-before.txt"; gpu_snapshot "$OUT/gpu-before.txt"
date -u +%FT%TZ > "$OUT/started"
set +e
apptainer exec --containall --cleanenv --no-home --writable-tmpfs \
  --bind "$OUT/verifier:/logs/verifier" "${args[@]}" --pwd /app/repo "$SIF" \
  "${unset_proxy[@]}" "${cmd[@]}" > "$OUT/console.log" 2>&1
code=$?
set -e
date -u +%FT%TZ > "$OUT/finished"; echo $code > "$OUT/exit"; uptime > "$OUT/load-after.txt"; gpu_snapshot "$OUT/gpu-after.txt"
b=$(busy_cpu); if [ -n "$b" ]; then echo "$b" > "$OUT/busy-after.txt"; mv "$OUT" "$OUT-busy"; echo "node busy after run: $b; renamed $OUT-busy, not counted" >&2; exit 5; fi
python3 -I -c 'import json,sys; r=json.load(open(sys.argv[1])); print(sys.argv[2], "exit", sys.argv[3], "speedup", r.get("speedup"), "reward", r.get("reward"), "base_ms", r.get("baseline_ms", r.get("base_ms")), "cand_ms", r.get("candidate_ms", r.get("cand_ms")), "hard fails", r.get("hard_fail_reasons"))' "$OUT/verifier/reward.json" "$MODE" "$code"
