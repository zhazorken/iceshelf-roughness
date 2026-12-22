"""Fig. 2 redesign (Dec 2026), "hero" layout.
a (large): roughness gain G against C10. Smoothing (blue) and roughening (red) halves, the threshold band with
   its message, the offset-linear family and the convective-shear u* scan as lines, each named melt process as a
   large labelled dot with a small inset of its melt-against-slope curve (the slope dependence that sets C10),
   and arrows for the stratification closures.
b (top right): melt against slope of the named processes (the slope dependence that sets C10);
c (bottom right): mean melt relative to the smooth shelf. (Old b, rms relief along the shelf, is Extended Data: ed_lines.py.)
Usage: python3 fig2_hero.py  -> figs/Fig3_contrast.pdf/.png (reads results_ed/)"""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from scipy.ndimage import gaussian_filter1d
import figures as F, main_figs as MF, shelfmelt as sm, experiments as ex
from figures import sel, ms, INK, MUTED, GRID, panel_label, save

R = F.load(["results_ed"]); COL = MF.COL; SH = MF.SHORT
BLUE, RED = "#e3edf6", "#f9e6e3"
HT = 5.75; K = 4.3 / HT                       # Dec 21: schematic strip (panel a) above the former a-c, now b-d
fig = plt.figure(figsize=(7.2, HT))
import fig2_schematic as SC
sa, _ = SC.panel(fig, [0.08, 0.815, 0.43, 0.165], [0.54, 0.815, 0.43, 0.165], INK)
ax = fig.add_axes([0.08, 0.12 * K, 0.54, 0.84 * K])

ax.axvspan(1.15, 1.18, color="#7d7d7d", alpha=0.55, lw=0, zorder=1)
ax.axhline(1, color=INK, lw=0.7, zorder=1)
ax.text(1.19, 7.3, "threshold: ~15% more melt\non a 10° face than on the shelf",
        fontsize=6.5, color=INK, ha="left", va="top")
# roughening (G > 1) and smoothing (G < 1) halves, shaded, with bold labels
ax.axhspan(1, 10, color=RED, lw=0, zorder=0); ax.axhspan(0.28, 1, color=BLUE, lw=0, zorder=0)
ax.text(11.7, 1.07, "G > 1: base roughens \u2191", fontsize=8, fontweight="bold", color="#b4441f", ha="right",
        va="bottom", zorder=8)
ax.text(11.7, 0.62, "G < 1: base smooths \u2193", fontsize=8, fontweight="bold", color="#1f5f99", ha="right",
        va="top", zorder=8)

# offset-linear family (grey) and convective-shear u* scan (orange)
rows = []
for a in sorted({r["label"] for r in sel(R, "contrast")}, key=float):
    rs = sel(R, "contrast", a); g = ms(rs, "G"); rows.append((np.mean([r["C10"] for r in rs]), g[0], g[2], g[3]))
if rows:
    rows = np.array(sorted(rows))
    ax.fill_between(rows[:, 0], rows[:, 2], rows[:, 3], color="#9a9a9a", alpha=0.35, lw=0, zorder=2)
    ax.plot(rows[:, 0], rows[:, 1], "-", color="#555555", lw=1.3, zorder=3)
    ax.text(3.2, 4.45, "offset-linear family", fontsize=6, color="#555555", ha="center")
sw = []
for f in sorted({r["label"] for r in sel(R, "dns u*")}, key=float):
    rs = sel(R, "dns u*", f, "dns")
    if rs: sw.append((float(f), np.mean([r["C10"] for r in rs]), ms(rs, "G")[0]))
for f, rs in ((1.0, sel(R, "ens", "base", "dns")), (0.2, sel(R, "ens", "base", "dnsQ"))):
    if rs: sw.append((f, np.mean([r["C10"] for r in rs]), ms(rs, "G")[0]))
if len(sw) > 1:
    sw = np.array(sorted(sw, key=lambda t: t[1]))
    ax.plot(sw[:, 1], sw[:, 2], "-", color=COL["dns"], lw=1.3, zorder=4)
    for f_, C_, G_ in sw:
        if f_ in (0.05, 0.1):
            ax.annotate(f"$u_*$\u00d7{f_:g}", (C_, G_), textcoords="offset points", xytext=(4, -10) if f_ == 0.05 else (9, -9),
                        fontsize=6, color=COL["dns"])
    ax.text(8.3, 2.75, "convective-shear,\n$u_*$ scaled 0 to 2", fontsize=6, color=COL["dns"], ha="center", va="top")

exec(open("fig2_hero_b.py").read())
