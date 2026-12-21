"""Rerun the inputs of the Extended Data figures that still showed v12 images (Dec 2026), with the current code:
- channels (ED Fig. 5, FigS4_channels): 0 and 30 degrees, shear / conv / dnsF, two seeds -> results_ed/
- pond production scan (ED Fig. 3b, FigS10_agingponds): convA, production 0.003 to 0.1 -> results_coarse/prod_*.pkl
- 1 km plan-view terrace runs (ED Fig. 4a, Fig6_spectra): terr2dZ ua 0.3/1, pooling on/off -> results_coarse/
Usage: python3 rerun_ed2.py NPROC
"""
import os, sys, time, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import experiments as ex, runner

HERE = os.path.dirname(os.path.abspath(__file__))
runner.RES = os.path.join(HERE, "results_ed")
PY = sys.executable
PROD = [0.003, 0.01, 0.03, 0.1]


def grid_jobs():
    by = {}
    for j in ex.JOBS:
        if j["group"] != "channels": continue
        j = dict(j); j["params"] = dict(j["params"])
        if j["host"] == "zm": j["params"]["Ly"] = 2e3
        by[j["name"]] = j
    return [j for j in by.values() if not os.path.exists(runner.path(j))]


def script(args):
    t = time.time()
    r = subprocess.run([PY] + args, cwd=HERE, capture_output=True, text=True)
    return " ".join(args), time.time() - t, (r.stdout.strip().splitlines() or [r.stderr[-300:]])[-1]


def task(x):
    return runner.work(x) if isinstance(x, dict) else script(x)


if __name__ == "__main__":
    T = grid_jobs()
    T += [["prod_scan.py", f"{f:g}", "conv", "4000", "20"] for f in PROD
          if not os.path.exists(f"{HERE}/results_coarse/prod_convA_prod{f:g}_Ly4000_dx20.pkl")]
    if not os.path.exists(f"{HERE}/results_coarse/terr2dZ_ua0.3_ph1_M0.5.pkl"): T.append(["terr2d_z.py"])
    if not all(os.path.exists(f"{HERE}/results_coarse/terr2dZ_ua{u}_ph{p}_M0.5.pkl") for u, p in (("0.3", 0), ("1", 1))):
        T.append(["terr2d_z2.py"])          # both sawtooth (no pooling) and smooth (1 mm/s) runs
    print(len(T), "tasks", flush=True); t0 = time.time()
    with Pool(int(sys.argv[1]), maxtasksperchild=2) as P:
        for i, (n, dt, st) in enumerate(P.imap_unordered(task, T), 1):
            print(f"[{i}/{len(T)} {(time.time()-t0)/60:5.1f} min] {n} {dt/60:.1f} min {st}", flush=True)
