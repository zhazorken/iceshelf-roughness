"""3D perspective of the terrace flank (run of Fig. 1d), seen from below and from the ocean side, so the staircase
reads at a glance. Used as a new panel at the end of the Fig. 1 "Flank scale" block.
draw(ax, r): renders on a matplotlib 3D axis. Vertical exaggeration 3x; colour = height above the mean flank."""
import numpy as np
import matplotlib
from matplotlib import cm
from matplotlib.colors import LightSource, Normalize


def draw(ax, r, x0=3.4, x1=5.9, y0=0.0, y1=1.6, stride=1, vexag=4.0, axes=True, fs=6.0, zoom=1.55,
         view=(-22, -62), xstep=0.5, ystep=0.5, zstep=50):
    """Base seen obliquely from below. Colour = slope (level steps pale, steep walls dark), so the staircase
    reads by colour as well as by shape; the 4 deg mean flank is kept. A 2.5 x 1.6 km patch of panel d is
    shown so the steps fill the panel; with axes=True the x, y, z axes are labelled (z in m, true values,
    drawn with the given vertical exaggeration)."""
    dx = float(r["params"]["dx"])
    F = r["field"].astype(float) + r["zbar"][None, :]
    x = r["x"] / 1e3; y = r["y"] / 1e3; s = (x >= x0) & (x <= x1); t = (y >= y0) & (y <= y1)
    Z = F[np.ix_(t, s)][::stride, ::stride]; X, Y = np.meshgrid(x[s][::stride], y[t][::stride])
    gy, gx = np.gradient(Z, dx * stride)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    norm = Normalize(0, 40); cmap = matplotlib.colormaps["magma_r"]
    rgb = cmap(norm(slope))
    ls = LightSource(azdeg=225, altdeg=30)
    shade = ls.hillshade(Z, vert_exag=vexag, dx=dx * stride, dy=dx * stride)
    rgb[..., :3] *= (0.6 + 0.4 * shade[..., None])
    zm = Z - Z.min()                                       # metres above the deepest point of the patch
    ax.plot_surface(X, Y, zm, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    ax.view_init(elev=view[0], azim=view[1])
    ax.set_xlim(x0, x1); ax.set_ylim(y[t][0], y[t][-1]); ax.set_zlim(0, float(zm.max()))
    ax.set_box_aspect((x1 - x0, y[t][-1] - y[t][0], float(zm.max()) / 1e3 * vexag), zoom=zoom)
    if not axes:
        ax.set_axis_off(); return cm.ScalarMappable(norm, cmap)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.set_pane_color((1, 1, 1, 0)); a._axinfo["grid"]["linewidth"] = 0.3; a._axinfo["grid"]["color"] = (0.85, 0.85, 0.85, 1)
    ax.tick_params(labelsize=fs, pad=-1)
    ax.set_xticks(np.arange(np.ceil(x0 / xstep) * xstep, x1 + 1e-6, xstep))
    ax.set_yticks(np.arange(np.ceil(y0 / ystep) * ystep, y1 + 1e-6, ystep))
    zt = zstep * np.arange(0, zm.max() // zstep + 1); ax.set_zticks(zt)
    ax.set_xlabel("x, along flow (km)", fontsize=fs, labelpad=-6)
    ax.set_ylabel("y (km)", fontsize=fs, labelpad=-7)
    ax.set_zlabel("z (m)", fontsize=fs, labelpad=-7)
    return cm.ScalarMappable(norm, cmap)
