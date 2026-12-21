"""Supplementary figure: terrace width against step height for every along-flow length-scale run (oned/scales_z.pkl),
the full set behind Fig. 3d. Base slope 2, 4 and 8 deg (ice speed 200 m/yr) and, on a 4 deg base, ice speed 100 and
500 m/yr (same melt dominance, so melt x0.5 and x2.5), two noise seeds each, near (1 to 3 km) and far (4.5 to 7.5 km)
from the GL. (b) Number of steps resolved in each window. Usage: python3 figs_scales.py -> figs/FigS18_lengthscales.pdf"""
import pickle, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import figures as F
from figures import save, panel_label, INK, MUTED, GRID

sc = pickle.load(open("oned/scales_z.pkl", "rb"))
CASES = [(dict(alpha=4.0), "4° base", "#009e73", "o"), (dict(alpha=8.0), "8° base", "#0072b2", "s"),
         (dict(alpha=2.0), "2° base", "#8f8f8f", "v"), (dict(U=100.0), "4°, melt ×0.5 (U = 100 m yr$^{-1}$)", "#e69f00", "^"),
         (dict(U=500.0), "4°, melt ×2.5 (U = 500 m yr$^{-1}$)", "#8f3e00", "D")]
match = lambda kw, c: all(kw.get(k) == v for k, v in c.items()) and (("U" in kw) == ("U" in c))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.35))
hh = np.linspace(1, 80, 50)
for a, ls in ((2, ":"), (4, "-"), (8, "--")):
    ax.plot(hh, hh / np.tan(np.deg2rad(a)), ls, color=MUTED, lw=0.8)
ax.text(12, 12 / np.tan(np.deg2rad(2)) - 10, "$h\\cot2°$", fontsize=6, color=MUTED, ha="left", va="top")
ax.text(34, 34 / np.tan(np.deg2rad(4)) + 12, "$h\\cot4°$", fontsize=6, color=MUTED, ha="right")
ax.text(64, 64 / np.tan(np.deg2rad(8)) - 20, "$h\\cot8°$", fontsize=6, color=MUTED, ha="right", va="top")
ax.add_patch(Rectangle((5, 100), 45, 620, fc="#e6e6e6", ec="none", zorder=0))
ax.text(48, 700, "Pine Island\nterraces", fontsize=6, ha="right", va="top", color=INK)
rows = []
for c, lab, col, mk in CASES:
    first = True
    for kw, mm in sc:
        if not match(kw, c): continue
        for key in ("near", "far"):
            h, L, n = mm[key]; rows.append((lab, key, kw.get("rng"), h, L, n))
            if np.isfinite(h) and np.isfinite(L):
                ax.plot(h, L, mk, color=col, ms=4.2, mfc=col if key == "far" else "white", mew=1.0,
                        label=lab if first else None); first = False
    if first: ax.plot([], [], mk, color=col, ms=4.2, label=lab + ": no steps")
ax.plot([], [], "o", color=INK, mfc="white", ms=4.2, label="open: 1 to 3 km; filled: 4.5 to 7.5 km")
ax.set_xlim(0, 66); ax.set_ylim(0, 720); ax.set_xlabel("step height (m)"); ax.set_ylabel("terrace width (m)")
ax.grid(color=GRID, lw=0.4); ax.legend(fontsize=5.8, loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9, handlelength=1.2)
panel_label(ax, "a")

# b: number of steps per window, per case (seeds side by side)
for i, (c, lab, col, mk) in enumerate(CASES):
    for kw, mm in sc:
        if not match(kw, c): continue
        for j, key in enumerate(("near", "far")):
            n = mm[key][2]; x = i + (j - 0.5) * 0.36 + (kw["rng"] - 0.5) * 0.12
            bx.bar(x, n, width=0.11, color=col, alpha=0.45 if key == "near" else 1.0, lw=0)
bx.set_xticks(range(len(CASES))); bx.set_xticklabels(["4°", "8°", "2°", "4°, ×0.5", "4°, ×2.5"])
bx.set_ylabel("steps in window"); bx.grid(axis="y", color=GRID, lw=0.4)
bx.text(0.02, 0.97, "pale: 1 to 3 km; dark: 4.5 to 7.5 km\n(two seeds each)", transform=bx.transAxes, fontsize=5.8, va="top")
panel_label(bx, "b")
F.OUT = "figs"; save(fig, "FigS18_lengthscales")
for r in rows: print(r)
