"""Referee-requested runs (Dec 2026; needs_ken_v18 A1a to A1e, A2, plus the corrected one-at-a-time creep row).
Fast version: every scan uses the 2 km wide domain (Ly = 2 km, as in the one-at-a-time tests) and two seeds.

Threshold scans (offset-linear family, offset a chosen so C10 spans about 1.03 to 1.8):
  base        baseline configuration on the 2 km domain (reference crossing)
  dTdz0       no ambient temperature gradient (A1a)
  strain      linear vertical-strain damping (A1b; shelfmelt strain=1)
  eta1e15     creep at 1e15 Pa s with the corrected density (A1c)
  smooth10/20 slope smoothing 10 and 20 m (A1d; 20 m grid, 2 km domain, not the 5 m grid of Text S5)
  U300/U3000  ice speed 300 and 3000 m/yr (A1e)
u* scan (A2): convective-shear melt (dns) with the tidal u* profile scaled by 0.06 to 0.09.
OAT creep (2 km domain): shear, conv, plume, dnsF at 1e14, 1e15, 1e16 Pa s, seed 1 and 2, corrected density.

Usage: python3 threshold_scans.py NPROC   -> results_scans/<name>.npz (resumable), then python3 scan_summary.py
"""
import os, sys, time, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
import shelfmelt as sm, experiments as ex

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_scans")
OFFSETS = [0.4, 0.3, 0.25, 0.2, 0.15, 0.1]          # C10 about 1.15, 1.23, 1.29, 1.39, 1.54, 1.82 at baseline
# gentler offsets for scans that already roughen at C10 = 1.15 (C10 about 1.10, 1.07, 1.03, 1.01)
LOW_OFFSETS = [0.5, 0.6, 0.761, 0.9]
LOW_SCANS = ("base", "dTdz0", "smooth10", "smooth20", "U300")
SEEDS = (1, 2)
B = dict(ex.BASE, Ly=2e3)
SCANS = {"base": {}, "dTdz0": dict(dTdz=0.0), "strain": dict(strain=1.0), "eta1e15": dict(creep_eta=1e15),
         "smooth10": dict(slope_smooth=10.0), "smooth20": dict(slope_smooth=20.0),
         "U300": dict(U_ice=300.0), "U3000": dict(U_ice=3000.0)}
USTAR = [0.06, 0.07, 0.08, 0.09]


def c10(p, regime):
    x, y, zb, u = sm.setup(p); dT = sm.thermal_driving(zb, p)
    sth = np.sin(np.arctan(np.abs(np.gradient(zb, p["dx"])))); f = sm.REGIMES[regime]
    return float(f(dT, np.full_like(sth, np.sin(np.deg2rad(10.0))), u, p).mean() / f(dT, sth, u, p).mean())


def jobs():
    J = []
    for scan, extra in SCANS.items():
        for a in OFFSETS + (LOW_OFFSETS if scan in LOW_SCANS else []):
            for s in SEEDS:
                p = ex.law(dict(B, seed=s, **extra), "dns", a)
                J.append(dict(name=f"scan__{scan}__a{a:g}__s{s}", group=f"scan {scan}", label=f"{a:g}",
                              variant="dns_a", regime="convection", seed=s, params=p))
    for f in USTAR:
        for s in SEEDS:
            regime, p = ex.variant(ex._q(dict(B, seed=s), f), "dns")
            J.append(dict(name=f"ustar__{f:g}__dns__s{s}", group="dns u*", label=f"{f:g}", variant="dns",
                          regime=regime, seed=s, params=p))
    for eta in (1e14, 1e15, 1e16):
        for v in ("shear", "conv", "plume", "dnsF"):
            for s in SEEDS:
                regime, p = ex.variant(dict(B, seed=s, creep_eta=eta), v)
                J.append(dict(name=f"oatcreep__{eta:g}__{v}__s{s}", group="creep closure", label=f"{eta:g}",
                              variant=v, regime=regime, seed=s, params=p))
        # 2 km references for the OAT panel baseline
    for v in ("shear", "conv", "plume", "dnsF"):
        for s in SEEDS:
            regime, p = ex.variant(dict(B, seed=s), v)
            J.append(dict(name=f"oatbase__{v}__s{s}", group="oat base", label="0", variant=v, regime=regime,
                          seed=s, params=p))
    return J


def work(j):
    f = os.path.join(RES, j["name"] + ".npz")
    if os.path.exists(f): return j["name"], 0.0, "skip"
    t = time.time()
    try:
        out = sm.run(j["params"], j["regime"])
    except Exception as e:
        return j["name"], time.time() - t, f"FAIL {e!r}"
    meta = {k: j[k] for k in ("name", "group", "label", "variant", "regime", "seed")}
    meta["params"] = {k: v for k, v in j["params"].items() if not isinstance(v, np.ndarray)}
    meta["C10"] = c10(j["params"], j["regime"])
    keep = ("G", "R0", "Rf", "mbar", "inc999", "thinmax", "x", "rms", "melt")
    np.savez_compressed(f + ".tmp.npz", meta=np.frombuffer(pickle.dumps(meta), dtype=np.uint8),
                        **{k: np.asarray(out[k]) for k in keep if k in out})
    os.replace(f + ".tmp.npz", f)
    return j["name"], time.time() - t, "ok G=%.2f" % out["G"]


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    J = [j for j in jobs() if not os.path.exists(os.path.join(RES, j["name"] + ".npz"))]
    J.sort(key=lambda j: -j["params"]["Lx"] / j["params"]["U_ice"] * 1e3 / j["params"]["dx"])   # longest first
    print(len(J), "jobs", flush=True); t0 = time.time()
    with Pool(int(sys.argv[1]), maxtasksperchild=4) as P:
        for i, (n, dt, st) in enumerate(P.imap_unordered(work, J), 1):
            print(f"[{i}/{len(J)} {(time.time()-t0)/60:5.1f} min] {n} {dt/60:.1f} min {st}", flush=True)
