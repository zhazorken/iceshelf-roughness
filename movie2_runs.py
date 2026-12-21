"""Runs with snapshots for Movie S2 (3D base): shear only, convection + shear, convection + ponds, all processes."""
import sys, pickle, time, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import shelfmelt as sm, experiments as ex
B = dict(ex.BASE, Ly=4e3, dx=20.0, seed=1, crev_Hmax=150.0, snap_years=0.5, snap_dx=40.0)
def case(k):
    if k == "shear": return ex.variant(B, "shear")                                   # tidal u*, 1-4 mm/s
    if k == "convshear": return ex.variant(ex._q(B, 0.05), "dns")                     # DNS law, weak currents (0.05-0.2 mm/s)
    if k == "convpond":
        r, q = ex.variant(B, "convA"); q.update(pool_prod=0.03); return r, q          # sin^(2/3) + 3% of meltwater kept
    if k == "all":
        r, q = ex.variant(ex._q(B, 0.2), "dnsF"); q.update(pool_mode="accumulate", pool_prod=0.03); return r, q
def work(k):
    f = f"results_coarse/movie2_{k}.pkl"
    if os.path.exists(f): return k, "skip"
    t = time.time(); regime, q = case(k); out = sm.run(q, regime)
    pickle.dump({kk: out[kk] for kk in ("x", "y", "zbar", "snap_t", "snaps", "snap_melt", "G", "inc999")} | {"params": q}, open(f, "wb"))
    return k, round(time.time() - t), "G %.2f" % out["G"]
if __name__ == "__main__":
    with Pool(2) as P:
        for r in P.imap_unordered(work, ["convpond", "all", "shear", "convshear"]): print(r, flush=True)
