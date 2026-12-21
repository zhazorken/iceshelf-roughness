"""List experiment groups in experiments.JOBS with how many runs exist on disk (results/, results_ed/) and their cost.
Usage: python tools/missing_runs.py"""
import os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments as ex

have = set()
for d in ("results", "results_ed"):
    if os.path.isdir(d):
        have |= {f[:-4] for f in os.listdir(d) if f.endswith(".npz")}
by = {}
for j in ex.JOBS:
    by[j["name"]] = j
c = collections.defaultdict(lambda: [0, 0, 0.0])
for j in by.values():
    k = (j["group"], j["host"])
    c[k][0] += 1; c[k][1] += j["name"] in have; c[k][2] += ex.cost(j) if j["name"] not in have else 0
for k, (n, h, cost) in sorted(c.items()):
    print(f"{k[0]:34s} {k[1]:4s} have {h:3d}/{n:3d}  missing cost {cost/1e9:7.1f}")
