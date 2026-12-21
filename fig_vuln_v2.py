"""Fig. 5 (Fig_vulnerability), Dec 2026 redesign: which melt mechanisms thin the ice most.
a: deepest incision / thickness for 40 m crevasses, grouped by melt-process family (bold header rows);
   diamond = below the smooth-shelf base (includes mean thinning), open circle = local relief, dots = seeds.
b: surface-crevasse depth (fraction of thickness) at which 1% of columns are cut through; lower = more vulnerable.
Inputs: results_coarse/vuln.pkl (vuln.py) and results_surface_frac.pkl (surface_frac.py), both from results_ed/.
The old b (incision against GL crevasse height) is in Extended Data: ed_lines_height.py via ed_lines.py.
Names and colours: figures.NAME / figures.SHORT / figures.COL. Panel c is in fig_vuln_v2_c.py.
Usage: python3 fig_vuln_v2.py -> figs/Fig_vulnerability.pdf"""
import pickle, glob, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import figures as F
from figures import save, INK, MUTED, GRID, COL, NAME
import shelfmelt as sm, vuln, surface_frac as SF

V = pickle.load(open("results_coarse/vuln.pkl", "rb"))
S = pickle.load(open("results_surface_frac.pkl", "rb")); D, res = S["D"], S["res"]
def d01(P, q=0.01):
    i = np.argmax(P >= q); return D[i] if P[i] >= q else np.nan

seed = {}                                   # seeded (no-melt) incision for 40, 120, 250 m crevasses
for h, pat in [(40, "results_ed/ens__base__shear__s1.npz"), (120, "results_ed/crevasseheight(steepwalls)__120__shear__s1.npz"),
               (250, "results_ed/crevasseheight(steepwalls)__250__shear__s1.npz")]:
    z = np.load(glob.glob(pat)[0]); rec = pickle.loads(z["meta"].tobytes()); p = dict(sm.P0, **rec["params"])
    seed[h] = vuln.incH(dict(params=p, x=z["x"], zbar=z["zbar"], field40=SF.seeded_field(p)))[0]

GROUPS = [("Shear-controlled", ["shear", "dns", "dnsQ"], COL["shear"]),
          ("Convective", ["theta", "conv", "mixed"], COL["conv"]),
          ("Plume-driven", ["plume"], COL["plume"]),
          ("+ flat stratification", ["convF", "plumeF", "dnsF", "shearF"], COL["dnsF"]),
          ("+ closed-basin ponds", ["convP", "dnsP", "shearA", "convA", "plumeA"], COL["convP"])]
LAB = dict(NAME, shear="Shear melt", plume="Plume-driven melt", dnsP="Conv.-shear, quiet + pooling")

fig = plt.figure(figsize=(7.2, 4.0))
gs = fig.add_gridspec(1, 2, width_ratios=[1.3, 0.85], wspace=1.0, left=0.25, right=0.975, top=0.9, bottom=0.14)

# ---------------------------------------------------------------- a
ax = fig.add_subplot(gs[0]); y = 0.0
for g, ks, gc in GROUPS:
    ks = sorted([k for k in ks if ("40", k) in V], key=lambda k: -np.mean([v[2] for v in V[("40", k)]]))
    if not ks: continue
    ax.text(-0.03, y, g, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.4,
            color=gc)
    y += 1
    for k in ks:
        a = np.array(V[("40", k)]); c = COL[k]
        ax.plot([a[:, 0].mean(), a[:, 2].mean()], [y, y], color=c, lw=0.9, alpha=0.55)
        ax.plot(a[:, 2], np.full(len(a), y), "o", ms=2.0, color=c, alpha=0.4, mew=0)
        ax.plot(a[:, 2].mean(), y, "D", ms=4.4, color=c, mec="white", mew=0.5, zorder=3)
        ax.plot(a[:, 0].mean(), y, "o", ms=3.6, mfc="white", mec=c, mew=0.9, zorder=3)
        ax.text(-0.03, y, LAB[k], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6, color=INK)
        y += 1
    y += 0.3
ax.axvline(seed[40], color=INK, ls=":", lw=0.9)
ax.set_ylim(y - 0.6, -0.7); ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlim(0, 0.75); ax.set_xlabel("deepest incision / ice thickness"); ax.grid(axis="x", color=GRID, lw=0.4)
ax.text(seed[40] + 0.012, y - 1.0, "seeded crevasses", fontsize=5.6, color=INK, va="center")
for yy, mk, kw, t in ((0.16, "D", dict(color=MUTED, mec="white"), "below smooth-shelf base (dots: seeds)"),
                      (0.10, "o", dict(mfc="white", mec=MUTED, mew=0.9), "local relief only")):
    ax.plot([0.40], [yy], mk, ms=4, transform=ax.transAxes, clip_on=False, **kw)
    ax.text(0.43, yy, t, transform=ax.transAxes, fontsize=5.8, va="center")

ax.text(-0.50, 1.06, "a", transform=ax.transAxes, fontsize=9, fontweight="bold")

# b (Dec 20): incision against GL crevasse height moved to Extended Data (ed_lines_height.py)
import os
if os.environ.get("PART", "main") != "main":
    pass
else:
    exec(open("fig_vuln_v2_c.py").read())
