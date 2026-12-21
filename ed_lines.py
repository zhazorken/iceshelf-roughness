"""Extended Data figure (FigED_lines), Dec 20, 2026: three line-plot panels moved out of the main figures.
a: rms relief < 2 km along the 40 km shelf for the named melt processes (was Fig. 3b; code from /tmp/bk_thin or
   the block below, same data: results_ed ens__base, four seeds, mean +- 1 s.d.)
b: along-flow spectra of four observed shelves and two model steps (was Fig. 5c; ed_lines_spec.py)
c: deepest incision below the smooth-shelf base against GL crevasse height (was Fig. 6b; ed_lines_height.py)
Each panel reuses the data-loading part of its parent script (fig4_shelves.py, fig_vuln_v2.py) with PART set so
that the parent does not draw its main figure.
Usage: python3 ed_lines.py -> figs/FigED_lines.pdf"""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
import figures as F, main_figs as MF
from figures import sel, INK, GRID, panel_label

fig = plt.figure(figsize=(7.2, 2.6))
POS = {"a": [0.06, 0.17, 0.24, 0.68], "b": [0.375, 0.17, 0.20, 0.68], "c": [0.80, 0.17, 0.17, 0.68]}

# ------------------------------------------------------------------ a: rms relief along the shelf (old Fig. 3b)
R = F.load(["results_ed"]); COL = MF.COL
bx = fig.add_axes(POS["a"])
LAB = {"dnsF": ("conv.-shear + flat strat.", 36.5, 21.3, "right"), "plume": ("plume-driven", 31.0, 13.6, "center"),
       "conv": ("sin$^{2/3}$ convection", 9.5, 18.0, "center"),
       "shear": ("no growth: shear, conv.-shear (tidal), sin$^{2/3}$ + pooling", 0.8, 1.1, "left")}
for v in ["shear", "dns", "conv", "plume", "convP", "dnsF"]:
    rs = sel(R, "ens", "base", v)
    if not rs: continue
    A = np.array([gaussian_filter1d(r["rms"], 4) for r in rs]); xs = rs[0]["x"] / 1e3
    flat = v in ("shear", "dns", "convP"); cv = "#9a9a9a" if flat else COL[v]
    if not flat: bx.fill_between(xs, A.mean(0) - A.std(0), A.mean(0) + A.std(0), color=cv, alpha=0.18, lw=0)
    bx.plot(xs, A.mean(0), color=cv, lw=0.9 if flat else 1.2)
    if v in LAB:
        t, xt, yt, ha = LAB[v]
        bx.text(xt, yt, t, fontsize=5.8, color=COL[v] if v != "shear" else "#6b6b6b", ha=ha, va="center",
                linespacing=1.0)
bx.set_xlim(0, 37); bx.set_ylim(0, 23.5); bx.grid(axis="y", color=GRID, lw=0.5)
bx.set_xlabel("distance from grounding line (km)", fontsize=6.5); bx.set_ylabel("rms relief < 2 km (m)", fontsize=6.5)
bx.tick_params(labelsize=6)
panel_label(bx, "a", x=-0.16, y=1.02)

# ------------------------------------------------------------------ b: spectra (old Fig. 5c)
os.environ["PART"] = "data"
g = {"__name__": "ed_b"}; exec(open("fig4_shelves.py").read(), g)
g.update(fig=fig, AXPOS=POS["b"]); exec(open("ed_lines_spec.py").read(), g)
ax = fig.axes[-1]; ax.get_legend().remove() if ax.get_legend() else None
h, l = ax.get_legend_handles_labels()
fig.legend(h, [t.replace(" (observed)", "").replace("model: ", "model, ") for t in l], fontsize=5.4, frameon=False,
           loc="upper left", bbox_to_anchor=(POS["b"][0] + POS["b"][2] + 0.005, POS["b"][1] + POS["b"][3]),
           handlelength=1.8, labelspacing=0.25)
panel_label(ax, "b", x=-0.2, y=1.13)

# ------------------------------------------------------------------ c: incision against crevasse height (old Fig. 6b)
g = {"__name__": "ed_c"}; exec(open("fig_vuln_v2.py").read(), g)
plt.close(g["fig"]); g.update(fig=fig, AXPOS=POS["c"]); exec(open("ed_lines_height.py").read(), g)
panel_label(fig.axes[-1], "c", x=-0.27, y=1.02)

F.OUT = "figs"; F.save(fig, "FigED_lines")
