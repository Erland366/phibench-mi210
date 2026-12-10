#!/usr/bin/env bash
# submit_row.sh NAME SHORT DATE WALL_S [--record] [--patch-subdir DIR] [--after COND] [--pool P]
#   Queue one CPU-lane row of the per-row protocol (CONTRACT.md) as gpu-pool jobs, from the project root:
#     SHORT-build   0 GPUs  defs/NAME.def from the task's Dockerfile (gen_def.py) and images/NAME.sif, if missing
#     SHORT-calib   0 GPUs  calibrate_cpu.sh: noop, negative, oracle x5, solve, under the node's GPU lock
#     SHORT-anchor  0 GPUs  pass marks, local anchor copy, images/NAME-epyc9334.sif
#     SHORT-serve   4 GPUs  serve_qwen.sh on the job's GPUs, until SHORT-stop
#     SHORT-solve   0 GPUs  run_qwen_code.sh (instruction.md verbatim, WALL_S seconds), once the server is ready
#     SHORT-stop    0 GPUs  writes the server's stop file when the solver ends, either way
#     SHORT-final   0 GPUs  QUIET=cpu final_score.sh after the server has stopped, under the node's GPU lock
#   --record: no calibration; SHORT-anchor takes the oracle speedups recorded in local-anchors.json (measured on
#   AMD EPYC 9334; refused on another CPU), so SHORT-calib is not queued.
#   Folders: $SOLVER_HOME/upstream/3bcefac/NAME (the task package), runs/DATE-SHORT-calibration,
#   runs/DATE-qwen-code-SHORT-1 (the solver run) and runs/DATE-qwen-code-SHORT-1-server (server log, ready/stop files).
#   Rule 2: the plans specs/calibration-SHORT-DATE.json and specs/qwen-code-SHORT-DATE.json must be committed first.
#   Timing jobs (SHORT-calib, SHORT-final) are --exclusive: nothing else of this runner runs beside them. That keeps
#   only the queue's own jobs away; their whole-node idle check and the node's GPU lock guard against everything else.
#   K2_GPU_LOCK must name the node's GPU lock file; it is written into the timing jobs' commands.
#   The runner: `bash tools/pool.sh start --gpus <4 GPUs> --slots 2` (the server plus one other job at a time).
#   --after COND: start SHORT-build only after COND (e.g. done:prev-final, to run rows one after another: the timing
#   steps of two rows at once would collide on the lock, and the second fails with exit 75).
#   GPU-lane tasks (timed on a GPU) are not covered; they are scored with `python -m phibench_mi210.enroot score`.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
usage() { awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; }
[ $# -ge 4 ] || { usage >&2; exit 2; }
NAME=$1 SHORT=$2 DATE=$3 WALL=$4; shift 4
PATCH_SUBDIR="" AFTER="" POOL=main RECORD=0
while [ $# -gt 0 ]; do
  case $1 in
    --record) RECORD=1; shift ;;
    --patch-subdir) PATCH_SUBDIR=${2:?}; shift 2 ;;
    --after) AFTER=${2:?}; shift 2 ;;
    --pool) POOL=${2:?}; shift 2 ;;
    *) echo "error: unknown argument $1" >&2; usage >&2; exit 2 ;;
  esac
done
LOCK=$(need_lock) || exit 1
cd "$REPO"
for plan in "specs/calibration-$SHORT-$DATE.json" "specs/qwen-code-$SHORT-$DATE.json"; do
  git ls-files --error-unmatch "$plan" >/dev/null 2>&1 || { echo "error: $plan is not committed; freeze the plan first (rule 2)" >&2; exit 1; }
  git diff --quiet HEAD -- "$plan" || { echo "error: $plan has uncommitted changes" >&2; exit 1; }
done
PKG=$SOLVER_HOME/upstream/3bcefac/$NAME
[ -f "$PKG/environment/Dockerfile" ] || { echo "error: no task package at $PKG" >&2; exit 1; }
C=$SOLVER_HOME/runs/$DATE-$SHORT-calibration
R=$SOLVER_HOME/runs/$DATE-qwen-code-$SHORT-1
SRV=$R-server
L=$SOLVER_HOME/local/$NAME-epyc9334
[ $RECORD = 1 ] && C=""
for d in $C "$R" "$SRV"; do [ ! -e "$d" ] || { echo "error: $d exists" >&2; exit 4; }; done
S=scripts/solver
env_lock="K2_GPU_LOCK=$(printf %q "$LOCK")"
env_patch="PATCH_SUBDIR=$(printf %q "$PATCH_SUBDIR")"
q() { printf %q "$1"; }
sub() { bash tools/pool.sh submit --pool "$POOL" "$@"; }

build="test -e $(q "$SOLVER_HOME/defs/$NAME.def") || python3 -I $S/gen_def.py $(q "$PKG") > $(q "$SOLVER_HOME/defs/$NAME.def")"
build+="; test -e $(q "$SOLVER_HOME/images/$NAME.sif") || bash $S/build_image.sh $(q "$SOLVER_HOME/defs/$NAME.def") $(q "$SOLVER_HOME/images/$NAME.sif")"
sub --name "$SHORT-build" --gpus 0 ${AFTER:+--after "$AFTER"} -- "set -e; $build"
if [ $RECORD = 1 ]; then
  sub --name "$SHORT-anchor" --gpus 0 --after "ok:$SHORT-build" -- "bash $S/anchor_row.sh $(q "$NAME") --record"
else
  sub --name "$SHORT-calib" --gpus 0 --exclusive --after "ok:$SHORT-build" -- \
    "$env_lock $env_patch bash $S/calibrate_cpu.sh $(q "$SOLVER_HOME/images/$NAME.sif") $(q "$PKG") $(q "$C")"
  sub --name "$SHORT-anchor" --gpus 0 --after "ok:$SHORT-calib" -- "bash $S/anchor_row.sh $(q "$NAME") $(q "$C")"
fi
sub --name "$SHORT-serve" --gpus 4 --after "ok:$SHORT-anchor" -- "bash $S/serve_qwen.sh $(q "$SRV")"
sub --name "$SHORT-solve" --gpus 0 --after "ok:$SHORT-anchor,$SRV/server.ready" -- \
  "PORT=\$(cat $(q "$SRV/server.ready")) PROMPT_FILE=$(q "$L/instruction.md") bash $S/run_qwen_code.sh $(q "$SOLVER_HOME/images/$NAME-epyc9334.sif") $(q "$L") $(q "$R") -1 $(q "$WALL")"
sub --name "$SHORT-stop" --gpus 0 --after "done:$SHORT-solve" -- "touch $(q "$SRV/server.stop")"
sub --name "$SHORT-final" --gpus 0 --exclusive --after "done:$SHORT-serve,done:$SHORT-solve" -- \
  "$env_lock QUIET=cpu bash $S/final_score.sh $(q "$R") $(q "$L") -1"
ts "queued row $SHORT ($NAME) on pool $POOL; follow with: bash tools/pool.sh status --pool $POOL"
