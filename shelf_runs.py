"""Model runs for seven ice shelves (Dec 2026, exploratory). Same 40 x 4 km process model and seeding as the
Pine Island build-up (buildup.py), with each shelf's own mean draft profile from BedMachine (obs_shelves.LINES),
a representative ocean temperature at the grounding-line depth and ice speed. Two melt configurations:
  shear:  shear melt, crevasses 40 to 250 m with 70 deg walls (build-up step b2)
  all:    convective-shear melt in reduced currents (tidal u* x 0.2) with flat stratification, same crevasses (b4)
The convective-shear amplitude is held at its baseline calibration, so melt responds to each shelf's thermal
driving (the paper's default renormalizes every process to the baseline smooth-shelf mean melt).
FORCING values are representative, not fitted, and need sources before they go into the paper.
Usage: python3 shelf_runs.py NPROC  -> results_shelves/<shelf>__<config>__s<seed>.pkl, then shelf_summary.py
"""
import os, sys, time, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
import shelfmelt as sm, experiments as ex, obs_shelves as O

OUT = "results_shelves"
# T_gl (deg C at the GL depth), dTdz (deg C per m, negative = colder upward), U (m/yr). Representative values.
FORCING = {
    "pig":      dict(T_gl=1.2,  dTdz=-3e-3, U_ice=3500.0),
    "thwaites": dict(T_gl=1.0,  dTdz=-3e-3, U_ice=2000.0),
    "dotson":   dict(T_gl=0.7,  dTdz=-3e-3, U_ice=500.0),
    "totten":   dict(T_gl=0.0,  dTdz=-2e-3, U_ice=800.0),
    "larsenc":  dict(T_gl=-1.8, dTdz=0.0,   U_ice=600.0),
    "ross":     dict(T_gl=-1.9, dTdz=0.0,   U_ice=800.0),
    "ronne":    dict(T_gl=-1.9, dTdz=0.0,   U_ice=400.0),
}
TALL = dict(crev_Hmax=250.0, crev_wall=70.0)
# convective-shear amplitude of the Pine Island build-up step b4 (baseline forcing, tidal u* x 0.2), held fixed
DNS_SCALE0 = ex.dnsmax(ex._q(dict(ex.BASE), ex.QUIET))["dns_scale"]


def geometry(k):
    s, Z, _ = O.transects(k); z = np.nanmedian(Z, 0)
    ok = np.isfinite(z); s, z = s[ok], z[ok]
    z_gl = float(np.median(z[s < 1e3])); z_front = float(np.median(z[s > 38e3]))
    g = np.polyfit(s[s < 4e3], z[s < 4e3], 1)[0]                    # rise per metre near the GL
    rise = z_front - z_gl
    th_far = float(np.clip(np.degrees(np.arctan(max(rise, 1.0) / 40e3)) * 0.5, 0.02, 0.3))
    th_gl = float(max(np.degrees(np.arctan(max(g, 0.0))), np.degrees(np.arctan(max(rise, 1.0) / 40e3)) * 1.5, th_far * 1.5))
    return dict(z_gl=z_gl, z_front=z_front, theta_gl=th_gl, theta_far=th_far)


def case(k, cfg, seed):
    b = dict(ex.BASE, Ly=4e3, dx=20.0, seed=seed, keep_field=True, **geometry(k), **FORCING[k], **TALL)
    if cfg == "shear":
        return ex.variant(b, "shear")
    regime, q = ex.variant(ex._q(b, ex.QUIET), "dnsF")
    q["dns_scale"] = DNS_SCALE0
    return regime, q


def work(arg):
    k, cfg, seed = arg
    f = os.path.join(OUT, f"{k}__{cfg}__s{seed}.pkl")
    if os.path.exists(f): return f, 0.0, "skip"
    t = time.time(); regime, q = case(k, cfg, seed); out = sm.run(q, regime)
    keep = {kk: out[kk] for kk in ("x", "y", "zbar", "field", "rms", "melt", "G", "inc999", "mbar", "R0", "Rf")}
    keep["params"] = q
    pickle.dump(keep, open(f, "wb"))
    return f, time.time() - t, "G %.2f mean melt %.1f m/yr" % (out["G"], out["mbar"])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for k in FORCING: print(k, {a: round(v, 3) for a, v in geometry(k).items()}, flush=True)
    items = [(k, c, s) for k in FORCING for c in ("shear", "all") for s in (1, 2)]
    with Pool(int(sys.argv[1]), maxtasksperchild=2) as P:
        for r in P.imap_unordered(work, items): print(r, flush=True)
