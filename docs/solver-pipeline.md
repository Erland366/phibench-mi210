# Solver pipeline: an open model solving a task, on a pool of GPU jobs

How a row's solver run is set up and queued on an MI210 node: Qwen3.8-27B served by vLLM, Qwen Code as the
solver, the task's own verifier as the judge. The scripts are in `scripts/solver/`. The queue is
[gpu-pool](https://github.com/Erland366/gpu-pool)'s `tools/pool.sh`, a pinned copy (version in
`tools/gpu-pool.version`).

This covers CPU-lane tasks, whose timing runs on the CPU (the `wro-*` rows of 2026-11-25). Tasks timed on a GPU
are scored with `python -m phibench_mi210.enroot score`.

## Which container tool

The solver pipeline uses **Apptainer** (1.5.3 on auh7 and 303): the solver works in a writable sandbox of the task
image (`--fakeroot --writable --contain --pid`), and the task images are built from Apptainer definitions that
`gen_def.py` writes from each task's Dockerfile. `enroot.py` (Enroot) stays the tool for scoring GPU-lane tasks,
as ADR 0006 records. gpu-pool's `run.sh` and `build.sh` are installed with the queue but not used here: `run.sh`
runs a read-only image on exactly one GPU, and the solver needs a writable sandbox and no GPU.

## Folders

Nothing in the scripts names a machine folder. `scripts/solver/lib.sh` reads the named root `$WORK` from
`specs/local-roots.json` and uses:

| Folder | Holds |
|---|---|
| `$WORK/phibench-apptainer/models/Qwen3.8-27B` | the model weights (55.6 GB) |
| `$WORK/phibench-apptainer/images/` | the vLLM image and the task images (`NAME.sif`, `NAME-epyc9334.sif`) |
| `$WORK/phibench-apptainer/defs/` | the Apptainer definitions the images are built from |
| `$WORK/phibench-apptainer/upstream/3bcefac/` | Φ-Bench task packages at the pinned dataset revision |
| `$WORK/phibench-apptainer/local/` | the task copies with the local anchor (`NAME-epyc9334`) |
| `$WORK/phibench-apptainer/runs/` | calibration runs, solver runs, server logs |
| `$WORK/agents/` | Node 26.12.1, its rpath copy, `lib-bookworm/libatomic.so.1`, Qwen Code 0.28.4 |

and from the named root `$SCRATCH`, a large local disk:

| Folder | Holds |
|---|---|
| `$SCRATCH/sandboxes/RUN` | each solver run's writable sandbox (an unpacked task image, several GB) and its `/tmp` |
| `$SCRATCH/apptainer-tmp`, `$SCRATCH/apptainer-cache` | Apptainer's temporary files and cache for pulls and builds (`APPTAINER_TMPDIR`, `APPTAINER_CACHEDIR`, unless already set) |
| `$SCRATCH/vllm-tmp-PORT` | the model server's `/tmp` |

Put both on large disks, not the root disk: on 303 `/`, `/tmp` and `/home` share 60 GB, and `/data` has the room.
On auh7-1b-gpu-219, `$SCRATCH` is on local disk, where the 2026-11-25 sandboxes were, and `$WORK` on `/vast`.

A sandbox stays after its run: `final_score.sh` scores in it, and the trace conversion reads its `/logs`, copied
to the run folder by `final_score.sh`. Remove `$SCRATCH/sandboxes/RUN` by hand once the run's final score is in the
experiment log and its records are stored.

## Setting up a new node

```bash
cp specs/local-roots.example.json specs/local-roots.json   # set WORK
bash scripts/solver/fetch_assets.sh                         # model, vllm, node, qwen-code; or name some of them
uv run --with huggingface_hub python scripts/solver/fetch_task.py wro-llamacpp-simd-q5k   # each task package
```

`fetch_assets.sh` pins every download: the model's revision, the vLLM image's digest, and the sha256 of Node, the
Debian libatomic package and patchelf; Qwen Code installs with `npm ci` from `scripts/solver/qwen-code/package-lock.json`.
A part whose target exists is not fetched again, only checked. Downloads go through the login shell's proxy.

Why an rpath copy of Node: slim task images have no `libatomic.so.1`, which Node needs. The copy's `bin/node` looks
for it in `/opt/agent/lib-bookworm`, so only Node loads it; the solver's own commands get no `LD_LIBRARY_PATH`.

On 2026-12-10 the `node` and `qwen-code` parts were fetched from scratch on auh7-1b-gpu-219: the rpath Node is
byte-identical to the copy the 2026-11-25 runs used. Qwen Code's install differs only in optional image-library
packages that npm chooses per platform (`sharp`); Qwen Code does not use them for text.

## Queueing a row

Start a runner on the node's four GPUs for phibench (ask first which ones; the split is per node), then queue rows:

```bash
export K2_GPU_LOCK=/tmp/<the node's GPU lock file>          # on 303: the deploy-bbq lock named in CLAUDE.md
bash tools/pool.sh start --gpus 4,5,6,7 --slots 2
bash scripts/solver/submit_row.sh wro-llamacpp-simd-q5k wro-llamacpp-q5k 2026-11-25 5400 --patch-subdir tests
bash tools/pool.sh status
```

`submit_row.sh NAME SHORT DATE WALL_S` refuses unless both plans, `specs/calibration-SHORT-DATE.json` and
`specs/qwen-code-SHORT-DATE.json`, are committed (rule 2). It queues seven jobs:

| Job | GPUs | Starts after | Does |
|---|---|---|---|
| `SHORT-build` | 0 | `--after COND`, if given | writes `defs/NAME.def` and builds `images/NAME.sif`, if missing |
| `SHORT-calib` | 0, exclusive | build | noop, negative, oracle ×5, solve (`calibrate_cpu.sh`) |
| `SHORT-anchor` | 0 | calib | pass marks, local anchor copy, `images/NAME-epyc9334.sif` |
| `SHORT-serve` | 4 | anchor | vLLM on the job's GPUs, port 8000 + the first GPU's index; writes the port into `server.ready`, stops on `server.stop` |
| `SHORT-solve` | 0 | anchor and `server.ready` | the Qwen Code session, `WALL_S` seconds, against the port in `server.ready` |
| `SHORT-stop` | 0 | solve ends, either way | writes `server.stop` |
| `SHORT-final` | 0, exclusive | serve and solve end | the end-of-session score (`final_score.sh`, `QUIET=cpu`) |

`--record` skips `SHORT-calib`: the anchor then comes from `scripts/solver/local-anchors.json`, the five oracle
speedups measured on auh7's AMD EPYC 9334 on 2026-11-25. `anchor_local.py` refuses it on any other CPU. On
2026-12-10 it rebuilt all five local copies byte-identical to the ones made from the calibration runs.

To run rows one after another, give the next row `--after done:PREV-final`. Two rows' timing steps at the same
time would collide on the lock; the second fails with exit 75.

## What keeps a timing run clean

- **The node's GPU lock.** `calibrate_cpu.sh`, `score_cpu_once.sh` and `final_score.sh` hold `K2_GPU_LOCK` with
  `flock -x -n` while they run. A held lock is an error (exit 75), not a wait.
- **The whole-node idle check.** Before and after each timing run: every GPU idle (rocm-smi), or for CPU-lane tasks
  no process above 10% of one core and, since 2026-12-10, all processes together at most 50% of one core (3 checks
  60 s apart before). The total closes a gap: a server with several worker processes could stay under 10% in each.
  The CPU check does not require idle GPUs, because on a shared node another project's GPUs may be busy all day; the
  rows of 2026-11-25 ran under the per-process check alone. Plans for new rows state which check they run under.
- **GPU state, recorded.** Each timing run keeps `gpu-before.txt` and `gpu-after.txt` (rocm-smi use, memory and GPU
  processes) next to its result, so a number can later be checked against what else ran on the node. A run that finds the node busy afterwards is renamed
  `*-busy` and not counted.
- **Exclusive jobs.** `SHORT-calib` and `SHORT-final` are `--exclusive`, so the queue starts nothing else of its own
  beside them. This only covers the queue's own jobs; the two checks above cover everything else.

## When a job fails

`bash tools/pool.sh status` shows it. If `SHORT-serve` fails before the server is ready, `SHORT-solve` waits for
`server.ready` for ever: read `runs/DATE-qwen-code-SHORT-1-server/server.log`, then requeue the server
(`pool.sh requeue SHORT-serve`) or remove the jobs after it (`pool.sh remove`). Failed runs are kept and recorded in
the experiment log (rule 1).
