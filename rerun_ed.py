"""Rerun the runs behind Extended Data Fig. 2 (FigED_incisions) and the one-at-a-time figure (FigS2_oat)
with the current code (creep density fix), so both figures can be regenerated (Dec 2026).

Jobs come from experiments.JOBS, deduplicated by name, with the conventions of the original reruns:
host "zm" jobs (convective-shear with flat stratification, one-at-a-time) use the 2 km wide domain (rerun2.py),
"GL slope (fixed ends)" dnsF jobs use 2 km (rerun3.py). Groups: the one-at-a-time groups, GL slope (fixed
ends), and the ensembles used by the two figures.
Usage: python3 rerun_ed.py NPROC [--list]  -> results_ed/<name>.npz (resumable, via runner.work)
Then:  python3 -c "import figures as F, main_figs as MF; R = F.load(['results_ed']); MF.fig4(R); F.figS_oat(R)"
"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import experiments as ex, runner, figures as F

runner.RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_ed")
ENS = ("convA", "convP", "shear", "dns", "plume", "dnsQ", "conv", "theta", "plumeF", "dnsF")
GROUPS = set(F.OAT_GROUPS) | {"GL slope (fixed ends)"}


def jobs():
    by = {}
    for j in ex.JOBS:
        if not (j["group"] in GROUPS or (j["group"] == "ens" and j["label"] == "base" and j["variant"] in ENS)):
            continue
        j = dict(j); j["params"] = dict(j["params"])
        if j["host"] == "zm" or (j["group"] == "GL slope (fixed ends)" and j["variant"].startswith("dns")):
            j["params"]["Ly"] = 2e3
        by[j["name"]] = j          # later definitions (zc / zm reruns) win, as in figures.load
    return [j for j in by.values() if j["group"] != "GL slope"]   # replaced by the fixed-ends test


if __name__ == "__main__":
    J = jobs()
    if "--list" in sys.argv:
        import collections
        c = collections.Counter((j["group"], j["variant"], j["params"]["Ly"]) for j in J)
        for k, v in sorted(c.items()): print(k, v)
        print(len(J), "jobs; cost", round(sum(ex.cost(j) for j in J) / 1e9, 1)); sys.exit()
    os.makedirs(runner.RES, exist_ok=True)
    J = [j for j in J if not os.path.exists(runner.path(j))]
    J.sort(key=ex.cost, reverse=True)
    print(len(J), "jobs", flush=True); t0 = time.time()
    with Pool(int(sys.argv[1]), maxtasksperchild=2) as P:
        for i, (n, dt, st) in enumerate(P.imap_unordered(runner.work, J), 1):
            print(f"[{i}/{len(J)} {(time.time()-t0)/60:5.1f} min] {n} {dt/60:.1f} min {st}", flush=True)
