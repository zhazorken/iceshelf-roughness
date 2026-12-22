"""Fig. 2 (Fig2_3d), Dec 2026: the model bases of Fig. 1 in 3D, seen obliquely from below.
Left column, shelf scale (windows of the 40 x 6 km runs of Fig. 1a-c, 2 km along-flow mean removed):
(a) shear melt preserves crevasses; (b) sin^(2/3) convection widens them into craters; (c) with 3% of the meltwater
retained, some crevasses survive and others widen.
Right column, 4 deg flank (1.5 to 8 km of the 8 x 3 km runs of Fig. 1d-i, full draft): (d) all mechanisms:
terraces; (e) no pooling: recesses; (f) u*a = 1 mm/s: smooth.
Colour = local slope, hillshaded. Each surface is rendered off-screen and cropped so that it fills its panel
(mplot3d fits its box into the shorter side of an axes) and the PDF stays small.
Usage: python3 fig2_3d.py  -> figs/Fig2_3d.pdf"""
import io, os, sys, pickle
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LightSource, Normalize
import figures as F
import main_figs as MF

W = 7.2
FS, FS_T, FS_H, FS_L = 6.2, 7.2, 7.4, 8.5
NORM, CMAP = Normalize(0, 40), matplotlib.colormaps["magma_r"]
SHELF_X = tuple(float(v) for v in os.environ.get("SHELF_X", "3,15").split(","))   # km window of a-c
FLANK_X = (1.5, 8.0)
VIEW_S = tuple(float(v) for v in os.environ.get("VIEW_S", "-35,-80").split(","))  # (elev, azim), from below
VIEW_F = (-30, -88)
VEX_S = float(os.environ.get("VEX_S", "8"))       # shelf: relief only, so more exaggeration
VLIM = 50.0                                       # relief colour range (m), as Fig. 1a-c
VEX_F = 4.0                                       # flank: includes the 4 deg mean slope


def render(Z, x, y, dx, vexag, view, px=6.0, dpi=500, by="slope"):
    """RGBA image of surface Z(y, x) (m; x, y in km), hillshaded and cropped to content; coloured by slope or, with
    by="relief", by Z on the diverging relief map of Fig. 1a-c (+-VLIM m)."""
    gy, gx = np.gradient(Z, dx)
    rgb = (F.DIV(Normalize(-VLIM, VLIM)(Z)) if by == "relief" else
           CMAP(NORM(np.degrees(np.arctan(np.hypot(gx, gy))))))
    shade = LightSource(azdeg=225, altdeg=30).hillshade(Z, vert_exag=vexag, dx=dx, dy=dx)
    rgb[..., :3] *= (0.6 + 0.4 * shade[..., None])
    zm = Z - Z.min(); X, Y = np.meshgrid(x, y)
    g = plt.figure(figsize=(px, px)); ax = g.add_axes([0, 0, 1, 1], projection="3d")
    ax.plot_surface(X, Y, zm, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    ax.view_init(elev=view[0], azim=view[1])
    ax.set_xlim(x[0], x[-1]); ax.set_ylim(y[0], y[-1]); ax.set_zlim(0, float(zm.max()))
    ax.set_box_aspect((x[-1] - x[0], y[-1] - y[0], float(zm.max()) / 1e3 * vexag), zoom=1.0)
    ax.set_axis_off()
    buf = io.BytesIO(); g.savefig(buf, format="png", dpi=dpi, transparent=True); plt.close(g); buf.seek(0)
    img = plt.imread(buf); a = img[..., 3] > 0.02
    r, c = np.where(a.any(1))[0], np.where(a.any(0))[0]
    return img[r[0]:r[-1] + 1, c[0]:c[-1] + 1]


def window(r, x0, x1, kind):
    dx = float(r["params"]["dx"]); x = r["x"] / 1e3; y = r["y"] / 1e3; s = (x >= x0) & (x <= x1)
    if kind == "shelf":
        Z = F.sm.highpass(r["field"].astype(float), dx)
    else:
        Z = r["field"].astype(float) + r["zbar"][None, :]
    st = 2 if dx < 15 else 1                          # ~20 m mesh in the render; finer is invisible at print size
    return Z[::st, s][:, ::st], x[s][::st], y[::st], dx * st


def load():
    R = F.load(["results"])
    shelf = [("Shear melt: crevasses preserved", F.sel(R, "showcase", "pig", "shear")[0]),
             ("sin$^{2/3}$ convection: crevasses widen into craters", F.sel(R, "showcase", "pig", "conv")[0])]
    p = pickle.load(open("results_coarse/mix_convA03show.pkl", "rb")); p["params"]["dx"] = float(p["params"]["dx"])
    shelf.append(("sin$^{2/3}$, 3% of meltwater retained: some preserved, some widened", p))
    titles = ["All mechanisms, weak current: terraces", "No pooling, weak current: recesses",
              "Stronger current ($u_{*a}$ = 1 mm s$^{-1}$): smooth"]
    flank = [(t, pickle.load(open(f, "rb"))) for t, (k, f, c, _) in zip(titles, MF.TERR_CASES)]
    return shelf, flank


def main():
    shelf, flank = load()
    imgs_s = [render(*window(r, *SHELF_X, "shelf"), VEX_S, VIEW_S, by="relief") for _, r in shelf]
    imgs_f = [render(*window(r, *FLANK_X, "flank"), VEX_F, VIEW_F) for _, r in flank]
    L, gap = 0.12, 0.22
    wcol = (W - 2 * L - gap) / 2
    hs = max(i.shape[0] / i.shape[1] for i in imgs_s) * wcol    # common row height for both columns
    hf = max(i.shape[0] / i.shape[1] for i in imgs_f) * wcol
    hrow = max(hs, hf); top = 0.40; rowgap = 0.04; TT = 0.17      # TT: height of a row title
    H = top + 3 * (TT + hrow) + 2 * rowgap + 0.42
    fig = plt.figure(figsize=(W, H))
    def axin(x, yt, w, h): return fig.add_axes([x / W, 1 - (yt + h) / H, w / W, h / H])
    cols = [(L, f"Shelf scale: {SHELF_X[1] - SHELF_X[0]:g} \u00d7 6 km, {SHELF_X[0]:g} to {SHELF_X[1]:g} km "
                f"from the GL\n({VEX_S:g}\u00d7 vertical exaggeration)", shelf, imgs_s, "abc"),
            (L + wcol + gap, f"4\u00b0 flank: {FLANK_X[0]:g} to {FLANK_X[1]:g} km \u00d7 3 km "
                             f"({VEX_F:g}\u00d7 vertical exaggeration)\n"
                             f"weak current: ambient friction velocity $u_{{*a}}$ = 0.3 mm s$^{{-1}}$",
             flank, imgs_f, "def")]
    for x0, head, runs, imgs, letters in cols:
        fig.text(x0 / W, 1 - 0.02 / H, head, va="top", fontsize=FS_H, color=F.INK, fontweight="semibold",
                 linespacing=1.2)
        y = top
        for (t, r), img, l in zip(runs, imgs, letters):
            fig.text(x0 / W, 1 - y / H, l, va="top", fontsize=FS_L, fontweight="bold", color=F.INK)
            fig.text((x0 + 0.17) / W, 1 - (y + 0.012) / H, t, va="top", fontsize=FS_T, color=F.INK)
            h = wcol * img.shape[0] / img.shape[1]
            ax = axin(x0, y + TT + (hrow - h) / 2, wcol, h); ax.imshow(img, interpolation="antialiased")
            ax.set_axis_off()
            y += TT + hrow + rowgap
    ya = H - 0.28                                    # flow arrow (left) and slope colorbar (right)
    ax = axin(L, ya - 0.06, wcol * 0.33, 0.12); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.annotate("", xy=(0.45, 0.75), xytext=(0.0, 0.75), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=F.INK))
    ax.text(0.0, 0.25, "ice flow; seen from below", fontsize=FS, va="center", color=F.INK)
    rb = fig.colorbar(cm.ScalarMappable(Normalize(-VLIM, VLIM), F.DIV), cax=axin(L + wcol * 0.35, ya, wcol * 0.65, 0.055),
                      orientation="horizontal")
    rb.set_label("relief z\u2032 in a\u2013c (m); red = melted upward", fontsize=FS, labelpad=1.5)
    rb.ax.tick_params(labelsize=FS, length=2, pad=1)
    cb = fig.colorbar(cm.ScalarMappable(NORM, CMAP), cax=axin(L + wcol + gap + wcol * 0.35, ya, wcol * 0.65, 0.055),
                      orientation="horizontal")
    cb.set_label("slope in d\u2013f (\u00b0)", fontsize=FS, labelpad=1.5); cb.ax.tick_params(labelsize=FS, length=2, pad=1)
    F.save(fig, os.environ.get("NAME", "Fig2_3d"))


if __name__ == "__main__":
    main()
