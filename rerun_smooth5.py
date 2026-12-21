"""Rerun the slope-smoothing runs at 5 m resolution (group "smoothing-5m", Supplementary slope-scale figure) with
the current code into results_ed/ (Dec 2026). Usage: python3 rerun_smooth5.py NPROC"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import experiments as ex, runner

runner.RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_ed")

if __name__ == "__main__":
    by = {}
    for j in ex.JOBS:
        if j["group"] != "smoothing-5m": continue
        j = dict(j); j["params"] = dict(j["params"])
        if j["host"] == "zm": j["params"]["Ly"] = 2e3
        by[j["name"]] = j
    J = sorted([j for j in by.values() if not os.path.exists(runner.path(j))], key=ex.cost, reverse=True)
    print(len(J), "jobs", flush=True); t0 = time.time()
    with Pool(int(sys.argv[1]), maxtasksperchild=1) as P:
        for i, (n, dt, st) in enumerate(P.imap_unordered(runner.work, J), 1):
            print(f"[{i}/{len(J)} {(time.time()-t0)/60:5.1f} min] {n} {dt/60:.1f} min {st}", flush=True)
