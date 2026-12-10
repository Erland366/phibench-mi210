#!/usr/bin/env python3
"""check_pass_marks.py CALIB_DIR : the calibration pass marks of the per-row protocol (CONTRACT.md).

noop and negative score 0; all 5 oracle runs are correct with speedup above 1 and no hard fail other than
speedup_not_above...; the reference solve is correct and within 10% of the oracle median. Exits 1 on a missed mark.
"""
import json
import statistics
import sys

c = sys.argv[1]


def r(n):
    return json.load(open(f"{c}/{n}/verifier/reward.json"))


assert r("noop-1")["reward"] == 0, "noop reward not 0"
assert r("negative-1")["reward"] == 0, "negative reward not 0"
o = [r(f"oracle-{i}") for i in range(1, 6)]
for d in o:
    assert d.get("correctness_frac", 1.0) == 1.0 and d["speedup"] > 1, d
    extra = [h for h in d.get("hard_fail_reasons", []) if not h.startswith("speedup_not_above")]
    assert not extra, extra
med = statistics.median(d["speedup"] for d in o)
s = r("solve-1")
assert s.get("correctness_frac", 1.0) == 1.0 and abs(s["speedup"] / med - 1) <= 0.10, (s["speedup"], med)
print("pass marks met; oracle median", med, "solve", s["speedup"])
