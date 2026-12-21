"""Regenerate the six runs that Fig. 1 (main_figs.fig2 -> Fig2_morphology) maps, with the current code.
  a, b: showcase shear and sin^(2/3) convection, 40 x 6 km at 10 m (experiments.SHOW, seed 1)
  c:    sin^(2/3) convection with 3% of meltwater kept in closed basins, 40-150 m crevasses (mix_scan convA03show)
  d-i:  plan-view terrace flank, 8 x 3 km of a 4 deg base (terr2d_wide): all mechanisms; no pooling; u*a = 1 mm/s
Usage: python3 fig1_runs.py NPROC   -> results/showcase__pig__*.npz (runner.work) and results_coarse/*.pkl
"""
import os, sys, time, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import experiments as ex, runner, shelfmelt as sm

os.makedirs("results_coarse", exist_ok=True); os.makedirs(runner.RES, exist_ok=True)
SHOWJOBS = {j["name"]: j for j in ex.JOBS if j["group"] == "showcase" and j["variant"] in ("shear", "conv")}


def work(item):
    kind, arg = item; t = time.time()
    if kind == "show":
        return runner.work(SHOWJOBS[arg])
    if kind == "pond":
        f = "results_coarse/mix_convA03show.pkl"
        if os.path.exists(f): return f, 0.0, "skip"
        base = dict(ex.BASE, Ly=6e3, dx=20.0, seed=1, keep_field=True, crev_Hmax=150.0, snap_years=0.5, snap_dx=40.0)
        regime, q = ex.variant(base, "convA"); q.update(pool_prod=0.03)
    else:
        import terr2d_z as T
        ua, ph = arg
        tag = "" if (ua == 3e-4 and ph == 1.0) else f"_ua{ua*1e3:g}_ph{ph:g}"
        f = f"results_coarse/terr2dZ_wide_Ly3000{tag}.pkl"
        if os.path.exists(f): return f, 0.0, "skip"
        q, regime = T.job(Ly=3e3, ua=ua, ph=ph)
    out = sm.run(q, regime); out["params"] = q
    pickle.dump(out, open(f, "wb"))
    return f, time.time() - t, "ok G=%.2f" % out["G"]


if __name__ == "__main__":
    items = [("show", n) for n in SHOWJOBS] + [("pond", None)] + [("terr", a) for a in ((3e-4, 1.0), (3e-4, 0.0), (1e-3, 1.0))]
    print(len(items), "jobs", [i[1] for i in items], flush=True)
    with Pool(int(sys.argv[1])) as P:
        for r in P.imap_unordered(work, items): print(r, flush=True)
