"""Movie S2: 3D view of the evolving ice-shelf base, seen from the ocean, for five combinations of melt processes.
Geometry: absolute ice base (mean draft plus relief). Color: hillshaded relief (along-flow mean or plane removed), as in
Movie S1, so small scallops and interference patterns stay visible. Dotted line: the smooth-shelf base along the near edge."""
import os, sys, pickle, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation, cm
from matplotlib.colors import LightSource, Normalize
from cmcrameri import cm as cmc
import shelfmelt as sm
plt.rcParams.update({"font.family": "Inter", "font.size": 9})

CASES = [("shear", "results_coarse/movie2_shear.pkl", "Shear melt (tidal currents)"),
         ("convshear", "results_coarse/movie2_convshear.pkl", "Convection + shear (DNS law, weak currents)"),
         ("convpond", "results_coarse/movie2_convpond.pkl", "Convection + meltwater ponds"),
         ("all", "results_coarse/movie2_all.pkl", "All processes"),
         ("terr", "results_coarse/movie_terr.pkl", "All processes on a 4° channel flank: terraces (8 km by 3 km)")]
CASES = [c for c in CASES if os.path.exists(c[1])]
R = {k: pickle.load(open(f, "rb")) for k, f, _ in CASES}
VL = 40.0; NORM = Normalize(-VL, VL); CMAP = cmc.vik
LS = LightSource(azdeg=300, altdeg=35)
nt = min(len(r["snap_t"]) for r in R.values())

def grid(r):
    S = r["snaps"]; nx = S.shape[2]; s = max(1, len(r["x"]) // nx)
    x = r["x"][::s][:nx]; y = r["y"][::s][: S.shape[1]]; zb = r["zbar"][::s][:nx]
    return x, y, zb, float(x[1] - x[0])
GR = {k: grid(R[k]) for k in R}

def relief(k, z):
    x, y, zb, dx = GR[k]
    if k == "terr":                       # plane fit along flow (as Fig. 1d and Movie S1)
        F = z + zb[None, :]; return F - np.polyval(np.polyfit(x, F.mean(0), 1), x)[None, :]
    return sm.highpass(z, dx)

H = 16.0; W = 16.0; n = len(CASES)
fig = plt.figure(figsize=(W, H * 0.68), dpi=100, facecolor="white")
FH = H * 0.68
axs = []
for i, (k, f, lab) in enumerate(CASES):
    yc = 0.855 - i * 0.165 - (0.03 if k == "terr" else 0)
    w = 1.0 if k != "terr" else 0.42
    side = W * w / FH                                     # square axes, width w of the figure
    ax = fig.add_axes([0.5 - w / 2, yc - side / 2, w, side], projection="3d", computed_zorder=False)
    ax.set_facecolor("none"); ax.patch.set_alpha(0)
    fig.text(0.02, yc + 0.045, lab, fontsize=12, fontweight="semibold", color="#222222",
             bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9), zorder=10)
    axs.append((k, ax))
ttl = fig.text(0.97, 0.965, "", ha="right", fontsize=15, fontweight="semibold", color="#222222")
cax = fig.add_axes([0.75, 0.10, 0.18, 0.010])
fig.colorbar(cm.ScalarMappable(NORM, CMAP), cax=cax, orientation="horizontal").ax.tick_params(labelsize=7.5, length=2)
cax.set_title("relief (m): red = melted upward into the ice", fontsize=8.5, color="#333333", pad=3)
fig.text(0.5, 0.006, "Ice-shelf base seen from the ocean; ice flows left to right from the grounding line. Top four panels: 40 km by 4 km. "
         "Dotted line: smooth base.", ha="center", fontsize=7.5, color="#666666")

def draw(i):
    for k, ax in axs:
        r = R[k]; x, y, zb, dx = GR[k]; z = r["snaps"][i].astype(float)
        rel = relief(k, z); Z = zb[None, :] + z
        X, Y = np.meshgrid(x / 1e3, y / 1e3)
        rgb = LS.shade(rel, cmap=CMAP, norm=NORM, blend_mode="soft", vert_exag=4, dx=dx, dy=dx)
        ax.clear(); ax.set_facecolor("none")
        ax.plot_surface(X, Y, Z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
        ax.plot(x / 1e3, np.zeros_like(x), zb, ":", color="#222222", lw=1.0, zorder=10)
        L = x[-1] / 1e3; Wd = y[-1] / 1e3
        ax.set_xlim(0, L); ax.set_ylim(0, Wd)
        if k == "terr":
            ax.set_zlim(zb.min() - 40, zb.max() + 120); ax.set_box_aspect((L / Wd, 1, 0.55), zoom=0.95)
        else:
            ax.set_zlim(-930, -250); ax.set_box_aspect((10, 1.4, 1.05), zoom=0.92)
        ax.view_init(elev=-22, azim=-90); ax.set_proj_type("ortho"); ax.set_axis_off()
    ttl.set_text(f"{R[axs[0][0]]['snap_t'][i]:4.1f} years")
    return []

if __name__ == "__main__":
    if "--frame" in sys.argv:
        draw(int(sys.argv[sys.argv.index("--frame") + 1])); fig.savefig(sys.argv[-1], dpi=100); sys.exit()
    ani = animation.FuncAnimation(fig, draw, frames=nt, blit=False)
    ani.save("figs/MovieS2.mp4", writer=animation.FFMpegWriter(fps=10, bitrate=12000, codec="libx264",
             extra_args=["-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2"]))
    draw(nt - 1); fig.savefig("figs/MovieS2_lastframe.png", dpi=100); print("frames", nt)
