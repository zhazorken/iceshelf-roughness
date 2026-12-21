"""Rerun the runs behind Fig. 5 (Fig_vulnerability) and Extended Data Fig. 4 (Fig6_spectra) with the current code
(creep density fix, Dec 2026), into results_ed/ next to the rerun_ed.py runs.

Jobs: "crevasse height (steep walls)" (40, 120, 250 m; shear, conv, plume, dnsF, dnsQ; one seed) and the base
ensemble members not in rerun_ed.py (shearF, convF, mixed, shearA, plumeA; four seeds). Same conventions as
rerun_ed.py (later job definitions win; host "zm" jobs on the 2 km wide domain).
Usage: python3 rerun_vuln.py NPROC [--list]
Then:  python3 vuln.py; python3 surface_frac.py; python3 fig_vuln.py; python3 fig_spectra.py
"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import experiments as ex, runner

runner.RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_ed")
ENS = ("shearF", "convF", "mixed", "shearA", "plumeA")


def jobs():
    by = {}
    for j in ex.JOBS:
        if not (j["group"] == "crevasse height (steep walls)"
                or (j["group"] == "ens" and j["label"] == "base" and j["variant"] in ENS)):
            continue
        j = dict(j); j["params"] = dict(j["params"])
        if j["host"] == "zm":
            j["params"]["Ly"] = 2e3
        by[j["name"]] = j
    return list(by.values())


if __name__ == "__main__":
    J = jobs()
    if "--list" in sys.argv:
        for j in sorted(J, key=lambda j: j["name"]): print(j["name"], j["host"], j["params"]["Ly"])
        print(len(J), "jobs; cost", round(sum(ex.cost(j) for j in J) / 1e9, 1)); sys.exit()
    os.makedirs(runner.RES, exist_ok=True)
    J = [j for j in J if not os.path.exists(runner.path(j))]
    J.sort(key=ex.cost, reverse=True)
    print(len(J), "jobs", flush=True); t0 = time.time()
    with Pool(int(sys.argv[1]), maxtasksperchild=2) as P:
        for i, (n, dt, st) in enumerate(P.imap_unordered(runner.work, J), 1):
            print(f"[{i}/{len(J)} {(time.time()-t0)/60:5.1f} min] {n} {dt/60:.1f} min {st}", flush=True)
