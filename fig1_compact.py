"""Fig. 1 (Fig2_morphology), compact layout that fits Nature's 180 x 170 mm (Dec 2026).
Top: shelf-scale maps a-c (40 x 6 km, true aspect) on the left; 3D close-up of the terrace flank (j) on the right.
Bottom: flank-scale maps, one column per run (relief d, f, h on top; melt e, g, i below), 8 x 3 km at true aspect,
with the relief and melt colorbars at the right of their rows. Called by main_figs.fig2.
All positions are in inches from the top-left corner of the figure (W x H)."""
import numpy as np
from matplotlib import cm
from matplotlib.colors import LogNorm, Normalize
from fig1_layout import scalebar

W, H = 7.2, 6.75          # bottom whitespace is trimmed by save (bbox_inches="tight")
WITH_3D = False          # Dec 20: the 3D views moved to their own figure (fig2_3d.py); True restores panel j
FS, FS_T, FS_H, FS_L = 5.8, 6.6, 7.2, 8.0        # ticks/labels, map titles, block headers, panel letters

FLANK_TITLES = ["All mechanisms: terraces\nweak current, $u_{*a}$ = 0.3 mm s$^{-1}$",
                "No pooling: recesses\nweak current, $u_{*a}$ = 0.3 mm s$^{-1}$",
                "Stronger current: smooth\n$u_{*a}$ = 1 mm s$^{-1}$"]
SHELF_TITLES = {"shear": "Shear melt: crevasses preserved",
                "conv": "sin$^{2/3}$ convection: crevasses widen into craters",
                "pond": "sin$^{2/3}$ convection, 3% of meltwater retained, 40\u2013150 m crevasses: some preserved, some widened"}


def axin(fig, x, ytop, w, h, **kw):
    return fig.add_axes([x / W, 1 - (ytop + h) / H, w / W, h / H], **kw)


def text(fig, x, ytop, s, **kw):
    return fig.text(x / W, 1 - ytop / H, s, va="top", **kw)


def letter(ax, s, x=-0.012, y=1.0):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS_L, fontweight="bold", ha="right", va="top")


def draw(fig, F, recs, order, T, vlim=50.0):
    box = dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88)
    L = 0.40                                     # left margin: letters and y tick labels
    # ------------------------------------------------------------------ shelf block (a-c)
    ws = 4.50 if WITH_3D else 6.10; hs = ws * 6 / 40; y = 0.02
    text(fig, L, y, "Shelf scale: 40 \u00d7 6 km, crevasses seeded at the grounding line", fontsize=FS_H,
         color=F.INK, fontweight="semibold")
    y += 0.20
    for i, (v, l) in enumerate(zip(order, "abc")):
        r = recs[v]; dx = float(r["params"]["dx"])
        lab = SHELF_TITLES.get(v, F.SHORT[v])
        text(fig, L, y, lab, fontsize=FS_T, color=F.INK); y += 0.135
        ax = axin(fig, L, y, ws, hs)
        Lx, Ly = r["x"][-1] / 1e3 + dx / 2e3, r["y"][-1] / 1e3 + dx / 2e3
        ax.imshow(F.hillshade(F.sm.highpass(r["field"].astype(float), dx), dx, vlim), extent=[0, Lx, 0, Ly],
                  origin="lower", aspect="equal", interpolation="antialiased")
        ax.text(0.995, 0.92, f"roughness gain G = {r['G']:.1f} ({'roughens' if r['G'] > 1 else 'smooths'});  "
                f"deepest incision {r['inc999']:.0f} m", transform=ax.transAxes,
                fontsize=FS, ha="right", va="top", color=F.INK, bbox=box)
        ax.set_xlim(0, 40); ax.set_ylim(0, 6); ax.set_yticks([0, 3, 6]); ax.spines[:].set_visible(False)
        ax.tick_params(length=2, labelsize=FS, pad=1.5); ax.set_ylabel("km", fontsize=FS, labelpad=1)
        if i < len(order) - 1: ax.set_xticklabels([])
        else: ax.set_xlabel("distance from grounding line (km)", labelpad=1, fontsize=FS)
        letter(ax, l, x=-0.045)
        if i == 0:
            scalebar(ax, 33.5, 0.6, 5.0, "5 km", F.INK)
            ax.annotate("", xy=(1.0, 1.075), xytext=(0.93, 1.075), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>", lw=0.8, color=F.INK, mutation_scale=7))
            ax.text(0.922, 1.075, "ice flow", transform=ax.transAxes, fontsize=FS, ha="right", va="center", color=F.INK)
        if v == "pond":
            for (xa, ya, xt, yt, t) in F.POND_ARROWS:
                ax.annotate(t, xy=(xa, ya), xytext=(xt, yt), fontsize=FS, color=F.INK, ha="center", va="center",
                            bbox=box, arrowprops=dict(arrowstyle="->", lw=0.7, color=F.INK))
        y += hs + 0.05
    y_shelf = y + 0.20                                  # below the x label of c
    cax = axin(fig, L + ws * (0.42 if WITH_3D else 0.60), y_shelf, ws * (0.58 if WITH_3D else 0.40), 0.055)
    cb = fig.colorbar(cm.ScalarMappable(Normalize(-vlim, vlim), F.DIV), cax=cax, orientation="horizontal")
    cb.set_label("relief z\u2032 (m), 2 km along-flow mean removed; red = melted upward", fontsize=FS, labelpad=1.5)
    cb.ax.tick_params(labelsize=FS, length=2, pad=1)
    if WITH_3D: y_shelf = draw_3d(fig, F, T, L + ws + 0.22, y_shelf)
    return draw_flank(fig, F, T, L, y_shelf + (0.50 if WITH_3D else 0.36), vlim, box)


def draw_3d(fig, F, T, x3, y_bot):
    """Panel j at the right of a-c; returns y_bot (unchanged)."""
    import fig1_terrace3d as T3
    w3 = W - x3 - 0.55                          # the z axis and its label sit to the right of the box
    text(fig, x3, 0.02, "Close-up of d, 4\u00d7 vertical exaggeration", fontsize=FS_H, color=F.INK)
    fig.text((x3 - 0.04) / W, 1 - 0.02 / H, "j", fontsize=FS_L, fontweight="bold", ha="right", va="top")
    ax3 = axin(fig, x3 - 0.02, 0.30, w3 + 0.02, y_bot - 0.36, projection="3d")
    sm_ = T3.draw(ax3, T[0][1], fs=FS, zoom=1.22)
    ax3.set_xticks([4.0, 4.5, 5.0, 5.5])                # no 3.5 tick: it would sit on map b
    jc = axin(fig, x3 + w3 * 0.12, y_bot, w3 * 0.76, 0.055)
    jb = fig.colorbar(sm_, cax=jc, orientation="horizontal"); jb.set_label("slope (\u00b0)", fontsize=FS, labelpad=1.5)
    jb.ax.tick_params(labelsize=FS, length=2, pad=1)
    return y_bot


def draw_flank(fig, F, T, L, y, vlim, box):
    """Panels d-i: one column per run, relief on top and melt below. Returns the bottom (inches from top)."""
    text(fig, L, y, "Flank scale: 8 \u00d7 3 km of a 4\u00b0 base; relief (d, f, h) above melt rate (e, g, i)",
         fontsize=FS_H, color=F.INK, fontweight="semibold")
    y += 0.20
    gap, rcol = 0.20, 0.62
    wp = (W - L - rcol - 2 * gap) / 3; hp = wp * 3 / 8
    yt = y + 0.27                                       # room for two-line column titles
    norm = LogNorm(0.3, 100); im = None
    for j, (k, r, c, _) in enumerate(T):
        dx = float(r["params"]["dx"]); Lx, Ly = r["x"][-1] / 1e3 + dx / 2e3, r["y"][-1] / 1e3 + dx / 2e3
        x0 = L + j * (wp + gap)
        text(fig, x0, y, FLANK_TITLES[j], fontsize=FS_T, color=F.INK, linespacing=1.1)
        ax = axin(fig, x0, yt, wp, hp)
        ax.imshow(F.hillshade(F.detrend_x(r), dx, vlim), extent=[0, Lx, 0, Ly], origin="lower", aspect="equal",
                  interpolation="antialiased")
        ax2 = axin(fig, x0, yt + hp + 0.06, wp, hp)
        im = ax2.imshow(np.maximum(r["meltfield"].astype(float), 0.05), extent=[0, Lx, 0, Ly], origin="lower",
                        aspect="equal", cmap="magma", norm=norm, interpolation="antialiased")
        fl, st = F.melt_stats(r)
        ax2.text(0.985, 0.94, (f"flat ice (<2\u00b0): {fl:.1f} m yr$^{{-1}}$\nsteep faces (>30\u00b0): {st:.0f} m yr$^{{-1}}$"
                               if st == st else f"flat ice (<2\u00b0): {fl:.1f} m yr$^{{-1}}$"),
                 transform=ax2.transAxes, fontsize=FS, ha="right", va="top", color=F.INK, bbox=box, linespacing=1.15)
        for a_, l in ((ax, "dfh"[j]), (ax2, "egi"[j])):
            a_.spines[:].set_visible(False); a_.tick_params(length=2, labelsize=FS, pad=1.5)
            a_.set_yticks([0, 1, 2, 3])
            if j: a_.set_yticklabels([])
            else: a_.set_ylabel("km", fontsize=FS, labelpad=1)
            letter(a_, l, x=-0.03 if j else -0.075)
        ax.set_xticklabels([])
        if j == 1: ax2.set_xlabel("along-flow distance (km)", labelpad=1, fontsize=FS)
        if j == 0: scalebar(ax, 6.6, 0.25, 1.0, "1 km", F.INK)
    xc = L + 3 * wp + 2 * gap + 0.08
    cb = fig.colorbar(cm.ScalarMappable(Normalize(-vlim, vlim), F.DIV), cax=axin(fig, xc, yt + 0.04, 0.07, hp - 0.08))
    cb.set_label("relief z\u2032 (m)", fontsize=FS, labelpad=1.5); cb.ax.tick_params(labelsize=FS, length=2, pad=1)
    mb = fig.colorbar(im, cax=axin(fig, xc, yt + hp + 0.10, 0.07, hp - 0.08))
    mb.set_ticks([1, 10, 100]); mb.set_ticklabels(["1", "10", "100"]); mb.ax.minorticks_off()
    mb.set_label("melt (m yr$^{-1}$)", fontsize=FS, labelpad=1.5); mb.ax.tick_params(labelsize=FS, length=2, pad=1)
    return yt + 2 * hp + 0.06 + 0.25
