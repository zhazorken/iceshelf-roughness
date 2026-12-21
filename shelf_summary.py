"""Compare the seven-shelf model runs (shelf_runs.py) with BedMachine (obs_shelves.py): rms relief at 2 to 20 km
along flow, same footprint and method as the Pine Island comparison (obs_compare.model_lines / psd_lines).
Usage: python3 shelf_summary.py  -> shelf_summary.txt and figs/FigED_shelves.pdf/.png"""
import glob, os, pickle
import numpy as np
import obs_compare as OC, obs_shelves as O, shelf_runs as S
from extract_shelves import OUTLETS

rows = []
for k, (name, sector, *_ ) in OUTLETS.items():
    s, Z, _ = O.transects(k); keep = (s > 0.5e3) & (s < 39.5e3); Z = Z[:, keep]; Z = Z[np.isfinite(Z).mean(1) > 0.75]
    kk, P = OC.psd_lines(OC.remove_mean_obs(Z)); obs = float(np.median(OC.band_rms(kk, P)))
    mod = {}
    for cfg in ("shear", "all"):
        v = []
        for f in sorted(glob.glob(f"{S.OUT}/{k}__{cfg}__s*.pkl")):
            r = pickle.load(open(f, "rb")); r["params"]["dx"] = float(r["params"]["dx"])
            xs, Zm = OC.model_lines(r); kk2, P2 = OC.psd_lines(OC.remove_mean_model(xs, Zm, r)); v.append(float(np.median(OC.band_rms(kk2, P2))))
        mod[cfg] = v
    f0 = S.FORCING[k]
    rows.append((k, name, sector, f0["T_gl"], f0["U_ice"], obs, mod["shear"], mod["all"]))

out = [f"{'shelf':28s} {'sector':22s} {'T_GL':>5s} {'U':>5s}  {'BedMachine':>10s}  {'model shear':>14s}  {'model all':>14s}",
       "  (rms relief at 2 to 20 km along flow, m; model: mean and range of two seeds)"]
for k, name, sector, T, U, obs, sh, al in rows:
    fmt = lambda v: f"{np.mean(v):5.1f} ({min(v):.0f}-{max(v):.0f})" if v else "   n/a"
    out.append(f"{name:28s} {sector:22s} {T:5.1f} {U:5.0f}  {obs:10.1f}  {fmt(sh):>14s}  {fmt(al):>14s}")
txt = "\n".join(out); open("shelf_summary.txt", "w").write(txt + "\n"); print(txt)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import figures as F
fig, ax = plt.subplots(figsize=(3.6, 3.2))
for k, name, sector, T, U, obs, sh, al in rows:
    c = "#d55e00" if "warm" in sector else "#0072b2"
    for v, mk in ((sh, "o"), (al, "D")):
        if v: ax.errorbar(obs, np.mean(v), yerr=[[np.mean(v) - min(v)], [max(v) - np.mean(v)]], fmt=mk, ms=4.5, color=c,
                          mfc="white" if mk == "o" else c, elinewidth=0.8, capsize=0)
    OFF = {"pig": (-30, 6), "ross": (5, -8), "larsenc": (5, -2), "thwaites": (5, 2), "totten": (5, 2), "dotson": (5, 2), "ronne": (5, 2)}
    ax.annotate(f"{name.split(' (')[0]} ({U:g} m/yr)", (obs, np.mean(al) if al else 0), textcoords="offset points",
                xytext=OFF.get(k, (4, 2)), fontsize=5.6)
lim = [2, 120]; ax.plot(lim, lim, ":", color=F.MUTED, lw=0.8)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(*lim); ax.set_ylim(*lim)
ax.set_xlabel("BedMachine rms relief, 2 to 20 km (m)", fontsize=6.5); ax.set_ylabel("model rms relief (m)", fontsize=6.5)
ax.plot([], [], "o", color=F.INK, mfc="white", label="shear melt, 40 to 250 m crevasses")
ax.plot([], [], "D", color=F.INK, label="+ convective-shear, flat stratification")
ax.plot([], [], "s", color="#d55e00", label="warm cavity"); ax.plot([], [], "s", color="#0072b2", label="cold cavity")
ax.legend(fontsize=5.4, loc="upper left", frameon=False); ax.tick_params(labelsize=6)
F.OUT = "figs"; F.save(fig, "FigED_shelves")
