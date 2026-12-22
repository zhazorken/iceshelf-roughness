"""Panels a and b of the Fig. 4 redesign (exec'd from fig4_shelves.py)."""
# a: Pine Island base and transects
ax = fig.add_axes([0.075, 0.555, 0.34, 0.41])
x, y = OT.X / 1e3, OT.Y / 1e3; m = (x > -1650) & (x < -1560); n = (y > -345) & (y < -250)
b = np.where(OT.FL, OT.BASE, np.nan)[np.ix_(n, m)]
im = ax.pcolormesh(x[m], y[n], b, cmap="cividis", vmin=-1000, vmax=-250, shading="auto", rasterized=True)
(x0, y0), (x1, y1) = OT.LINES["pig"]; L = np.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / L, (y1 - y0) / L
for o in np.arange(-4e3, 4.01e3, 1e3):
    ax.plot([(x0 - uy * o) / 1e3, (x0 + ux * 40e3 - uy * o) / 1e3], [(y0 + ux * o) / 1e3, (y0 + uy * 40e3 + ux * o) / 1e3],
            color="white", lw=0.5 if o else 1.1, alpha=0.9)
ax.annotate("GL", xy=(x0 / 1e3, y0 / 1e3), xytext=(x0 / 1e3 + 15, y0 / 1e3 + 5), fontsize=FS, color=INK,
            arrowprops=dict(arrowstyle="-", lw=0.6, color=INK))
ax.set_aspect("equal"); ax.tick_params(labelsize=6, length=2)
ax.set_xticks([-1640, -1620, -1600, -1580]); ax.set_yticks([-340, -320, -300, -280, -260])
ax.set_xlabel("x (km, polar stereographic)", fontsize=FS); ax.set_ylabel("y (km)", fontsize=FS)
ax.set_title("Pine Island", fontsize=6.5, loc="left")
cax = fig.add_axes([0.09, 0.49, 0.31, 0.012])
cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.set_label("ice base (m), BedMachine Antarctica v3", fontsize=6)
cb.ax.tick_params(labelsize=6, length=2)
panel_label(ax, "a", x=-0.12, y=1.0)

# b (Dec 20, v3): local rms of the 2-20 km relief against distance from the GL, over all along-flow lines
# (observed: nine transects; model: lines every 500 m across the 4 km domain at the 500 m footprint): median
# (line) and interquartile range (band) of the 5 km running rms. Five shelves (Thwaites and Ross left out:
# rifting and GL-inherited relief), and three model steps on the same axis.
from scipy.ndimage import gaussian_filter1d as _g1, uniform_filter1d as _u1
def bandpass(z, ds, lo=2000.0, hi=20000.0):
    z = np.asarray(z, float); ok = np.isfinite(z); z = np.interp(np.arange(len(z)), np.nonzero(ok)[0], z[ok])
    return _g1(z, lo / 2.355 / ds, mode="nearest") - _g1(z, hi / 2.355 / ds, mode="nearest")
def local_rms(s_, Z, ds, L=8000.0, mean=None):
    """relief = departure from the shelf-mean draft (observed: median of the transects; model: zbar)."""
    Z = np.asarray(Z, float); Z = Z - (np.nanmedian(Z, 0) if mean is None else mean)[None, :]
    B = np.array([bandpass(z, ds) for z in Z]); R = np.sqrt(_u1(B ** 2, max(1, int(round(L / ds))), axis=1, mode="nearest"))
    return s_, np.percentile(R, 25, 0), np.median(R, 0), np.percentile(R, 75, 0)
SHOWB = ["pig", "totten", "ronne", "larsenc", "dotson"]
OBSC = {"pig": "#000000", "totten": "#555555", "ronne": "#8a8a8a", "larsenc": "#b0b0b0", "dotson": "#b0b0b0"}
OBSL = {"pig": "-", "totten": "-", "ronne": "-", "larsenc": "--", "dotson": "-"}
ax = fig.add_axes([0.50, 0.56, 0.31, 0.40]); LBL = []
MEDS = []
for k in SHOWB:
    o = OBS[k]; s_, lo, md, hi = local_rms(o["s"], o["Z"], OC.DS); mm = s_ > 3e3
    MEDS.append(np.interp(np.arange(3e3, 39.5e3, 250.0), s_, md))
    if k in ("pig", "dotson"):
        ax.plot(s_[mm] / 1e3, md[mm], color=OBSCOL[k], lw=1.6, ls="-" if k == "pig" else (0, (4, 1.5)), zorder=4)
        LBL.append([float(np.mean(md[mm][-12:])), o["name"] + " (observed)", OBSCOL[k]])
sg = np.arange(3e3, 39.5e3, 250.0) / 1e3; MEDS = np.array(MEDS)
ax.fill_between(sg, MEDS.min(0), MEDS.max(0), color="#bdbdbd", alpha=0.55, lw=0, zorder=1)
ax.text(4.0, 33.0, "gray band: range of five observed shelves", fontsize=FS - 0.3, color="#6b6b6b", va="top")
NSTEP = [k_ for k_ in ("b1", "b3", "b4") if k_ in MOD]
ZBAR = {}
for k_ in NSTEP:
    _r = pickle.load(open(f"results_coarse/build_{k_}.pkl", "rb")); ZBAR[k_] = (_r["x"], _r["zbar"]); del _r
for k_ in NSTEP:
    d = MOD[k_]; zb_ = np.interp(d["xs"], ZBAR[k_][0], ZBAR[k_][1])
    s_, lo, md, hi = local_rms(d["xs"], d["Z"], d["xs"][1] - d["xs"][0], mean=zb_); mm = s_ > 3e3
    ax.plot(s_[mm] / 1e3, md[mm], color=d["c"], lw=1.6, zorder=5)
    LBL.append([float(np.mean(md[mm][-12:])), {"b1": "step 1: shear melt", "b3": "step 3: + conv.-shear",
                "b4": "step 4: + flat stratification"}[k_], d["c"]])
ax.set_xlim(3, 40); ax.set_ylim(0, 35); ax.grid(axis="y", color=GRID, lw=0.4)
LBL.sort(key=lambda t: t[0]); dy = 0.055 * ax.get_ylim()[1]
for i in range(1, len(LBL)): LBL[i][0] = max(LBL[i][0], LBL[i - 1][0] + dy)
for yv, t, c in LBL: ax.text(40.6, yv, t, fontsize=FS - 0.3, va="center", color=c)
ax.tick_params(labelsize=6, length=2); ax.set_xlabel("distance from grounding line (km)", fontsize=FS)
ax.set_ylabel("local rms relief, 2 to 20 km (m)", fontsize=FS)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.set_title("observed shelves (brown) and model steps (blue, cumulative)", fontsize=6.2, loc="left", color=INK, pad=3)

panel_label(ax, "b", x=-0.12, y=1.0)
exec(open("fig4_shelves_c.py").read())
