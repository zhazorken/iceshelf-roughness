"""Fig. 1 (Fig2_morphology), Dec 2026 layout: two labelled blocks, each at its own true aspect ratio.
Shelf scale: a-c, 40 x 6 km at equal aspect, 5 km scale bar, relief colorbar directly under the block.
Flank scale: relief d, f, h (left) and melt e, g, i (right), 8 x 3 km at equal aspect, 1 km scale bar,
relief and melt colorbars under their own columns. Called by main_figs.fig2."""
import numpy as np
import matplotlib.patheffects as pe
from matplotlib import cm
from matplotlib.colors import LogNorm, Normalize


def scalebar(ax, x0, y0, km, label, ink):
    ln, = ax.plot([x0, x0 + km], [y0, y0], color="white", lw=2.0, solid_capstyle="butt", zorder=6)
    ln.set_path_effects([pe.Stroke(linewidth=3.2, foreground=ink), pe.Normal()])
    t = ax.text(x0 + km / 2, y0 + 0.08, label, color="white", fontsize=6.2, ha="center", va="bottom", zorder=6,
                fontweight="semibold")
    t.set_path_effects([pe.withStroke(linewidth=1.6, foreground=ink)])


def shelf_block(fig, F, recs, order, L, Rt, y, fy, W, vlim, letters, box):
    """Maps a-c. Returns the new y (figure fraction) below the block's colorbar."""
    h = (Rt - L) * W * 6 / 40
    fig.text(L, y + fy(0.08), "Shelf scale: 40 km from the grounding line", fontsize=8, fontweight="bold", color=F.INK)
    for i, v in enumerate(order):
        y -= fy(h) + (fy(0.08) if i else 0.0)
        ax = fig.add_axes([L, y, Rt - L, fy(h)])
        r = recs[v]; dx = float(r["params"]["dx"])
        Lx, Ly = r["x"][-1] / 1e3 + dx / 2e3, r["y"][-1] / 1e3 + dx / 2e3
        ax.imshow(F.hillshade(F.sm.highpass(r["field"].astype(float), dx), dx, vlim), extent=[0, Lx, 0, Ly],
                  origin="lower", aspect="equal", interpolation="antialiased")
        lab = F.SHORT[v] if v != "shear" else "Shear melt (same base as convective-shear melt with tidal $u_*$)"
        ax.text(0.006, 0.9, lab, transform=ax.transAxes, fontsize=6.8, fontweight="semibold", va="top", color=F.COL[v], bbox=box)
        ax.text(0.994, 0.9, f"G = {r['G']:.1f}   deepest incision {r['inc999']:.0f} m", transform=ax.transAxes,
                fontsize=6.2, va="top", ha="right", color=F.INK, bbox=box)
        ax.set_xlim(0, 40); ax.set_ylim(0, 6); ax.set_yticks([0, 3, 6]); ax.spines[:].set_visible(False)
        ax.tick_params(length=2, labelsize=6); ax.set_ylabel("km", fontsize=6, labelpad=1)
        if i < len(order) - 1: ax.set_xticklabels([])
        else: ax.set_xlabel("distance from grounding line (km)", labelpad=1, fontsize=6.5)
        ax.text(-0.06, 0.5, next(letters), transform=ax.transAxes, fontsize=9, fontweight="bold", va="center")
        if i == 0: scalebar(ax, 33.5, 0.6, 5.0, "5 km", F.INK)
        if v == "pond":
            for (xa, ya, xt, yt, t) in F.POND_ARROWS:
                ax.annotate(t, xy=(xa, ya), xytext=(xt, yt), fontsize=6.3, color=F.INK, ha="center", va="center", bbox=box,
                            arrowprops=dict(arrowstyle="->", lw=0.8, color=F.INK))
    y -= fy(0.60)
    cax = fig.add_axes([L + (Rt - L) * 0.6, y, (Rt - L) * 0.4, fy(0.07)])
    cb = fig.colorbar(cm.ScalarMappable(Normalize(-vlim, vlim), F.DIV), cax=cax, orientation="horizontal")
    cb.set_label("relief z\u2032 (m), 2 km along-flow mean removed; red = melted upward", fontsize=6, labelpad=2)
    cb.ax.tick_params(labelsize=6, length=2)
    return y


def flank_block(fig, F, T, L, Rt, y, fy, W, vlim, letters, box):
    """Maps d-i. Returns the final y."""
    fig.text(L, y, "Flank scale: 8 \u00d7 3 km of a 4\u00b0 base; relief (left), melt rate (right)", fontsize=8,
             fontweight="bold", color=F.INK)
    gap = 0.05; wp = (Rt - L - gap) / 2; h = wp * W * 3 / 8
    norm = LogNorm(0.3, 100); im = None
    for j, (k, r, c, title) in enumerate(T):
        dx = float(r["params"]["dx"]); Lx, Ly = r["x"][-1] / 1e3 + dx / 2e3, r["y"][-1] / 1e3 + dx / 2e3
        y -= fy(h) + fy(0.30)
        ax = fig.add_axes([L, y, wp, fy(h)])
        ax.imshow(F.hillshade(F.detrend_x(r), dx, vlim), extent=[0, Lx, 0, Ly], origin="lower", aspect="equal",
                  interpolation="antialiased")
        ax.text(0.0, 1.04, title, transform=ax.transAxes, fontsize=6.6, fontweight="semibold", color=c, va="bottom")
        ax.text(-0.13, 0.5, next(letters), transform=ax.transAxes, fontsize=9, fontweight="bold", va="center")
        ax.set_ylabel("km", fontsize=6, labelpad=1); ax.set_yticks([0, 1, 2, 3])
        ax2 = fig.add_axes([L + wp + gap, y, wp, fy(h)])
        im = ax2.imshow(np.maximum(r["meltfield"].astype(float), 0.05), extent=[0, Lx, 0, Ly], origin="lower",
                        aspect="equal", cmap="magma", norm=norm, interpolation="antialiased")
        fl, st = F.melt_stats(r)
        ax2.text(0.99, 0.94, f"flats {fl:.1f}, faces >30° {st:.0f} m yr$^{{-1}}$" if st == st else f"flats {fl:.1f} m yr$^{{-1}}$",
                 transform=ax2.transAxes, fontsize=6, ha="right", va="top", color=F.INK, bbox=box)
        ax2.text(-0.06, 0.5, next(letters), transform=ax2.transAxes, fontsize=9, fontweight="bold", va="center")
        ax2.set_yticks([0, 1, 2, 3]); ax2.set_yticklabels([])
        for a_ in (ax, ax2):
            a_.spines[:].set_visible(False); a_.tick_params(length=2, labelsize=6)
            if j < len(T) - 1: a_.set_xticklabels([])
            else: a_.set_xlabel("along-flow distance (km)", labelpad=1, fontsize=6.5)
        if j == 0: scalebar(ax, 6.6, 0.25, 1.0, "1 km", F.INK)
    y -= fy(0.60)
    cax = fig.add_axes([L + wp * 0.1, y, wp * 0.8, fy(0.07)])
    cb = fig.colorbar(cm.ScalarMappable(Normalize(-vlim, vlim), F.DIV), cax=cax, orientation="horizontal")
    cb.set_label("relief z\u2032 (m), plane fitted along flow removed", fontsize=6, labelpad=2); cb.ax.tick_params(labelsize=6, length=2)
    mcax = fig.add_axes([L + wp + gap + wp * 0.1, y, wp * 0.8, fy(0.07)])
    mcb = fig.colorbar(im, cax=mcax, orientation="horizontal"); mcb.set_label("melt rate (m yr$^{-1}$)", fontsize=6, labelpad=2)
    mcb.ax.tick_params(labelsize=6, length=2)
    return y


def terrace3d_block(fig, F, r, L, Rt, y, fy, H3, letters):
    """Panel j: 3D close-up of the terrace flank of panel d (x 3.4 to 5.9 km, y 0 to 1.6 km), seen from below,
    with labelled x, y, z axes; full width."""
    import fig1_terrace3d as T3
    fig.text(L, y, "Terraces in 3D: close-up of panel d seen from below (4\u00d7 vertical exaggeration)",
             fontsize=8, fontweight="bold", color=F.INK)
    fig.text(L - 0.06, y, next(letters), fontsize=9, fontweight="bold")
    y -= fy(H3) + fy(0.55)                    # room for the x and y tick labels, which sit on top in this view
    ax = fig.add_axes([L - 0.02, y - fy(0.20), (Rt - L) * 0.92, fy(H3) + fy(0.40)], projection="3d")
    sm_ = T3.draw(ax, r)
    cax = fig.add_axes([Rt - 0.015, y + fy(H3) * 0.12, 0.012, fy(H3) * 0.72])
    cb = fig.colorbar(sm_, cax=cax); cb.set_label("slope (°)", fontsize=6); cb.ax.tick_params(labelsize=6, length=2)
    return y
