#!/usr/bin/env bash
# calibrate_cpu.sh SIF TASK_DIR OUTDIR : the frozen calibration order of a CPU-lane task (plans
#   specs/calibration-*.json): noop, negative, oracle x5, solve, one run at a time.
#   Holds the node's GPU lock (K2_GPU_LOCK) for the whole order; before each run waits for the node to be quiet
#   (3 checks 60 s apart). Stops on a busy-after run or a failed step. PATCH_SUBDIR: see score_cpu_once.sh.
set -uo pipefail
source "$(dirname "$0")/lib.sh"
hold_lock "$0" "$@"
SIF=$1 TASK=$2 OUT=$3 S=$(dirname "$0")
mkdir -p "$OUT"
steps=(noop:noop-1 negative:negative-1 oracle:oracle-1 oracle:oracle-2 oracle:oracle-3 oracle:oracle-4 oracle:oracle-5 solve:solve-1)
for st in "${steps[@]}"; do
  m=${st%%:*} n=${st##*:}
  QUIET=cpu wait_quiet
  bash "$S/score_cpu_once.sh" "$SIF" "$TASK" "$m" "$OUT/$n"; c=$?
  [ $c -eq 0 ] || { echo "step $n stopped with code $c" >&2; exit $c; }
done
ts "calibration done"
