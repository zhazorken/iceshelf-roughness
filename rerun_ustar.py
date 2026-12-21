"""Convective-shear u* scan for Fig. 2a (group "dns u*" in experiments.JOBS, 40 x 4 km, two seeds),
plus the offset-linear "contrast" family at 4 km, rerun with the current code into results_ed/.
Usage: python3 rerun_ustar.py NPROC"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import experiments as ex, runner

runner.RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_ed")
if __name__ == "__main__":
    by = {j["name"]: j for j in ex.JOBS if j["group"] in ("dns u*", "contrast")}
    J = [j for j in by.values() if not os.path.exists(runner.path(j))]
    J.sort(key=ex.cost, reverse=True)
    print(len(J), "jobs", flush=True); t0 = time.time()
    with Pool(int(sys.argv[1]), maxtasksperchild=2) as P:
        for i, (n, dt, st) in enumerate(P.imap_unordered(runner.work, J), 1):
            print(f"[{i}/{len(J)} {(time.time()-t0)/60:5.1f} min] {n} {dt/60:.1f} min {st}", flush=True)
