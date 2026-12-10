#!/usr/bin/env bash
# anchor_row.sh NAME (CALIB_DIR | --record) : write the local anchor copy ($SOLVER_HOME/local/NAME-epyc9334,
#   defs/NAME-epyc9334.def) and build images/NAME-epyc9334.sif.
#   CALIB_DIR: check the calibration's pass marks first, then take its 5 oracle runs.
#   --record: take the 5 oracle speedups recorded in local-anchors.json (same CPU only; no calibration run).
#   Exit 6: a pass mark missed (nothing written). Exit 7: the anchor step failed.
set -euo pipefail
source "$(dirname "$0")/lib.sh"
NAME=$1 SRC=$2 S=$(dirname "$0")
if [ "$SRC" = --record ]; then
  python3 -I "$S/anchor_local.py" "$NAME" --record || { echo "error: anchor step failed" >&2; exit 7; }
else
  python3 -I "$S/check_pass_marks.py" "$SRC" || { echo "error: pass mark missed; the row stops here" >&2; exit 6; }
  python3 -I "$S/anchor_local.py" "$NAME" --calibration "$SRC" || { echo "error: anchor step failed" >&2; exit 7; }
fi
bash "$S/build_image.sh" "$SOLVER_HOME/defs/$NAME-epyc9334.def" "$SOLVER_HOME/images/$NAME-epyc9334.sif"
