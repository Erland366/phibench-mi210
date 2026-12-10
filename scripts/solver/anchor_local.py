#!/usr/bin/env python3
"""anchor_local.py NAME (--calibration CALIB_DIR | --record) : the local anchor step of the per-row protocol (CONTRACT.md).

Takes the median of 5 oracle speedups, from either
  --calibration CALIB_DIR   the 5 runs CALIB_DIR/oracle-*/verifier/reward.json of a calibration on this node, or
  --record                  the 5 speedups recorded for NAME in scripts/solver/local-anchors.json (measured on
                            auh7, AMD EPYC 9334); refused unless this node's CPU is the recorded one,
and writes, under $SOLVER_HOME (set by scripts/solver/lib.sh):
  local/NAME-epyc9334/       a copy of upstream/3bcefac/NAME with the anchor replaced in
                             tests/verifier-correctness-manifest.json (and in a hard-coded `ref_speedup=<x>` line of
                             tests/test.sh, if the package has one), and in task.toml's ref_speedup and calibrated_on
                             (the upstream file kept as task.toml.upstream-3bcefac)
  defs/NAME-epyc9334.def     the built image with only /opt/verifier-correctness-manifest.json replaced
Fails loudly on fewer than 5 oracle runs, an incorrect one, or more than one hard-coded anchor line. Writes nothing
that names the node or a path (solver-visible: /opt/verifier-correctness-manifest.json).
"""
import argparse
import glob
import json
import os
import re
import shutil
import statistics
import sys


ap = argparse.ArgumentParser()
ap.add_argument("name")
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument("--calibration")
src.add_argument("--record", action="store_true")
a = ap.parse_args()
name = a.name
data = os.environ.get("SOLVER_HOME") or sys.exit("SOLVER_HOME is not set; source scripts/solver/lib.sh first")
record_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local-anchors.json")
up, loc = f"{data}/upstream/3bcefac/{name}", f"{data}/local/{name}-epyc9334"
assert os.path.isdir(up), f"{up} missing (fetch_task.py {name})"

if a.record:
    rec = json.load(open(record_file))["tasks"]
    assert name in rec, f"{name} not in local-anchors.json; calibrate it here with --calibration"
    cpu = re.findall(r"(?m)^model name\s*:\s*(.+)$", open("/proc/cpuinfo").read())
    assert cpu and all(rec[name]["cpu"] in c for c in cpu), (
        f"this node's CPU {sorted(set(cpu))} is not {rec[name]['cpu']}: the recorded anchor does not apply here")
    sp = [round(float(x), 6) for x in rec[name]["oracle_speedups"]]
    assert len(sp) == 5, sp
    source = "recorded on auh7"
else:
    runs = sorted(glob.glob(f"{a.calibration}/oracle-[0-9]/verifier/reward.json"))
    assert len(runs) == 5, runs
    sp = []
    for r in runs:
        d = json.load(open(r))
        assert d.get("correctness_frac", 1.0) == 1.0 and d["speedup"] > 1, (r, d)
        sp.append(round(float(d["speedup"]), 6))
    source = "measured here"
med = statistics.median(sp)
assert not os.path.exists(loc), f"{loc} exists"
shutil.copytree(up, loc, symlinks=True)

mp = f"{loc}/tests/verifier-correctness-manifest.json"
m = json.load(open(mp))
old = m["ref_speedup"]
if a.record:
    want = json.load(open(record_file))["tasks"][name]
    assert float(old) == float(want["upstream_anchor"]) and med == want["anchor"], (old, med, want)
m["ref_speedup"] = med
m["upstream_ref_speedup"] = old
m["local_calibration"] = "re-measured on AMD EPYC 9334: median of 5 oracle runs (" + ", ".join(str(x) for x in sorted(sp)) + ")"
json.dump(m, open(mp, "w"), indent=2, ensure_ascii=False)
open(mp, "a").write("\n")

tp = f"{loc}/tests/test.sh"
t = open(tp).read()
hits = re.findall(r"(?m)^ref_speedup=([0-9.]+)[ \t]*$", t)
assert len(hits) <= 1, hits
if hits:
    assert float(hits[0]) == float(old), (hits, old)
    t = re.sub(r"(?m)^ref_speedup=[0-9.]+[ \t]*$", f"ref_speedup={med}", t)
    open(tp, "w").write(t)

# task.toml: the same anchor and the CPU it was measured on (metadata; the verifier reads the manifest), upstream kept
kp = f"{loc}/task.toml"
k = open(kp).read()
for key in ("ref_speedup", "calibrated_on"):
    assert len(re.findall(rf"(?m)^{key} = .*$", k)) == 1, (key, kp)
shutil.copy2(kp, f"{kp}.upstream-3bcefac")
k = re.sub(r"(?m)^ref_speedup = [0-9.]+", f"ref_speedup = {med}", k)
k = re.sub(r'(?m)^calibrated_on = ".*"', 'calibrated_on = "AMD EPYC 9334"', k)
open(kp, "w").write(k)

open(f"{data}/defs/{name}-epyc9334.def", "w").write(f"""Bootstrap: localimage
From: {data}/images/{name}.sif

# The upstream image with only the calibration manifest replaced by the local anchor (ref_speedup {med}, median of 5
# oracle runs on AMD EPYC 9334; upstream {old}). Written by scripts/solver/anchor_local.py.
%files
    {data}/local/{name}-epyc9334/tests/verifier-correctness-manifest.json /opt/verifier-correctness-manifest.json

%post
    python3 -c "import json; m=json.load(open('/opt/verifier-correctness-manifest.json')); assert m['ref_speedup']=={med}, m; print('anchor', m['ref_speedup'])"
""")
print(f"anchor {med} ({source}; upstream {old}); oracle runs {sorted(sp)}; test.sh line replaced: {bool(hits)}",
      file=sys.stdout)
