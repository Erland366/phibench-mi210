# lib.sh: shared settings and checks of the solver scripts; `source` it, do not run it.
#
# Folders (none is written in a script; all come from the named root $WORK, see src/phibench_mi210/roots.py):
#   $SOLVER_HOME = $WORK/phibench-apptainer   images/, defs/, models/, cache/, upstream/, local/, runs/, logs/
#   $AGENTS      = $WORK/agents               Node, Qwen Code and the libatomic copy, mounted at /opt/agent
#   $SCRATCH (root)                           solver sandboxes (sandboxes/), Apptainer's temporary files and cache;
#                                             a large local disk, not the root disk (an unpacked task image is GBs)
# scripts/solver/fetch_assets.sh fills $SOLVER_HOME and $AGENTS on a new machine.
#
# Timing runs need the whole node quiet (CLAUDE.md rule 3): every GPU idle (busy_gpus), and for CPU-lane tasks no
# process above 10% CPU (busy_cpu). They hold the node's GPU lock, named by K2_GPU_LOCK, taken with `flock -x -n`:
# a held lock is an error, not a wait.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
WORK=$(python3 -I "$REPO/src/phibench_mi210/roots.py" WORK) || {
  echo "error: \$WORK is not set on this machine (see specs/local-roots.example.json)" >&2; exit 1; }
SCRATCH=$(python3 -I "$REPO/src/phibench_mi210/roots.py" SCRATCH) || {
  echo "error: \$SCRATCH is not set on this machine (see specs/local-roots.example.json)" >&2; exit 1; }
SOLVER_HOME=$WORK/phibench-apptainer
AGENTS=$WORK/agents
# Apptainer's pulls and builds write GBs to APPTAINER_TMPDIR (default /tmp) and APPTAINER_CACHEDIR (default ~)
export APPTAINER_TMPDIR=${APPTAINER_TMPDIR:-$SCRATCH/apptainer-tmp} APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$SCRATCH/apptainer-cache}
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
export REPO WORK SCRATCH SOLVER_HOME AGENTS

ts() { echo "[$(date -u +%FT%TZ)] $*"; }

need_lock() {  # the node's GPU lock file, from K2_GPU_LOCK
  [ -n "${K2_GPU_LOCK:-}" ] || { echo "error: K2_GPU_LOCK is not set; it names this node's GPU lock file" >&2; exit 1; }
  printf '%s\n' "$K2_GPU_LOCK"; }

hold_lock() {  # `hold_lock "$0" "$@"` at the top of a timing script: runs the script again under the lock and exits
  [ "${PHIBENCH_LOCK_HELD:-}" = 1 ] && return 0   # already held by this script or the one that called it
  local lock c=0; lock=$(need_lock) || exit 1
  PHIBENCH_LOCK_HELD=1 flock -x -n -E 75 "$lock" bash "$@" || c=$?
  [ $c -eq 75 ] && echo "error: the node's GPU lock $lock is held by another job; not run" >&2
  exit $c; }

busy_gpus() {  # rocm-smi indices of GPUs in use or holding over 20 MiB; fails when rocm-smi gives no per-GPU numbers
  rocm-smi --showuse --showmeminfo vram | python3 -I -c '
import re, sys
s = sys.stdin.read()
u = dict(re.findall(r"GPU\[(\d+)\]\s*: GPU use \(%\): (\d+)", s))
m = dict(re.findall(r"GPU\[(\d+)\]\s*: VRAM Total Used Memory \(B\): (\d+)", s))
if not u or u.keys() != m.keys():
    sys.exit("rocm-smi gave no per-GPU use and memory; cannot tell whether the node is idle")
print(" ".join(g for g in sorted(u, key=int) if int(u[g]) or int(m[g]) > 20 * 2**20))'; }

# CPU quiet (2026-12-10): no process above 10% of one core over 5 s, AND all processes together at most 50% of one
# core (a multi-process server can stay under 10% in each process). Claude Code sessions and top itself excepted.
CPU_PROC_MAX=10 CPU_TOTAL_MAX=50
busy_cpu() {  # what makes the node busy for a CPU timing run, one item per line; empty when quiet
  top -b -n 2 -d 5 -w 512 | awk -v pmax=$CPU_PROC_MAX -v tmax=$CPU_TOTAL_MAX '
    /^top -/ {frame++} frame==2 && $1 ~ /^[0-9]+$/ {
      cmd=""; for (i=12;i<=NF;i++) cmd=cmd" "$i
      if (cmd ~ /(^| )(claude|top)( |$)/) next
      total += $9
      if ($9+0 > pmax) print $1":"$9"%:"substr(cmd,2,60) }
    END { if (total > tmax) printf "total:%.1f%%\n", total }'; }

gpu_snapshot() {  # FILE: rocm-smi use, memory and GPU processes at this moment, kept next to a timing result.
  # A record, not a check: a failing rocm-smi is written into FILE and the run goes on.
  { date -u +%FT%TZ
    rocm-smi --showuse --showmeminfo vram 2>&1 || echo "rocm-smi failed: exit $?"
    rocm-smi --showpids 2>&1 || echo "rocm-smi --showpids failed: exit $?"; } > "$1"; }

busy() {  # QUIET=gpu (default) or QUIET=cpu
  case ${QUIET:-gpu} in gpu) busy_gpus ;; cpu) busy_cpu ;; *) echo "error: QUIET must be gpu or cpu" >&2; exit 2 ;; esac; }

wait_quiet() {  # 3 quiet checks 60 s apart (QUIET=cpu) or one (QUIET=gpu), giving up after MAX_WAIT_S (default 3600)
  local need=1 ok=0 start=$SECONDS b
  [ "${QUIET:-gpu}" = cpu ] && need=3
  while [ $ok -lt $need ]; do
    b=$(busy) || exit 1
    if [ -z "$b" ]; then ok=$((ok+1)); else ok=0; fi
    [ $ok -ge $need ] && break
    [ $((SECONDS - start)) -lt "${MAX_WAIT_S:-3600}" ] || { echo "error: node not quiet after ${MAX_WAIT_S:-3600} s: $b" >&2; exit 3; }
    sleep 60
  done
  ts "quiet"; }

unset_proxy=(env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy -u ALL_PROXY -u all_proxy -u NO_PROXY -u no_proxy)
