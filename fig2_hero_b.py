"""Second half of the Fig. 2 hero layout (exec'd from fig2_hero.py): named processes with melt-vs-slope
insets, closure arrows, axes, and the b/c strip."""
import numpy as np
import matplotlib, matplotlib.ticker

def slope_curve(v):
    """Melt against slope (0-30 deg), normalized to the mean smooth-shelf melt, from the run's own melt law."""
    rs = sel(R, "ens", "base", v)
    if not rs: return None
    p = rs[0]["params"]; reg = rs[0]["regime"]
    x_, y_, zb_, u_ = sm.setup(p); dT = sm.thermal_driving(zb_, p)
    sth0 = np.sin(np.arctan(np.abs(np.gradient(zb_, p["dx"])))); f = sm.REGIMES[reg]
    m0 = f(dT, sth0, u_, p).mean(); th = np.linspace(0, 30, 61)
    return th, np.array([f(dT, np.full_like(sth0, np.sin(np.deg2rad(t))), u_, p).mean() / m0 for t in th])

NAMED = [("shear", "shear melt\n(and convective-shear, tidal)", (8, -18), None),
         ("plume", "plume-driven", (-60, 4), None),
         ("conv", "sin$^{2/3}$\nconvection", (-46, -4), None),
         ("theta", "convective\nterm only", (-34, 10), None)]
pts = {}
for v, lab, off, ins in NAMED:
    rs = sel(R, "ens", "base", v)
    if not rs: continue
    C = np.mean([r["C10"] for r in rs]); g = ms(rs, "G"); pts[v] = (C, g[0])
    ax.plot(C, g[0], "o", ms=8.5, color=COL[v], mec="white", mew=1.0, zorder=7)
    ax.annotate(lab, (C, g[0]), textcoords="offset points", xytext=off, fontsize=6.8, color=COL[v], zorder=7)
for v, base, t, off in (("dnsF", "dns", "+ flat stratification", (23, -2)),
                        ("convP", "conv", "+ pooling", (6, -4)), ("convA", "conv", "+ aging ponds", (6, -4))):
    rs = sel(R, "ens", "base", v); b = pts.get(base) or ((np.mean([r["C10"] for r in sel(R, "ens", "base", base)]),
                                                            ms(sel(R, "ens", "base", base), "G")[0]) if sel(R, "ens", "base", base) else None)
    if not rs or b is None: continue
    tgt = (b[0] * (1.0 if v != "convA" else 1.07), ms(rs, "G")[0])
    ax.annotate("", xy=tgt, xytext=b, arrowprops=dict(arrowstyle="-|>", lw=1.0, color=COL[v], shrinkA=5, shrinkB=3), zorder=6)
    ax.plot(*tgt, "D" if v != "convA" else "s", ms=5, color=COL[v], mec="white", mew=0.6, zorder=7)
    ax.annotate(t, tgt, textcoords="offset points", xytext=off, fontsize=6, color=COL[v])
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.95, 12); ax.set_ylim(0.28, 10)
ax.set_xticks([1, 1.15, 1.5, 2, 3, 5, 10]); ax.set_xticklabels(["1", "1.15", "1.5", "2", "3", "5", "10"])
ax.set_yticks([0.3, 0.5, 1, 2, 5, 10]); ax.set_yticklabels(["0.3", "0.5", "1", "2", "5", "10"])
ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel("low-angle contrast $C_{10}$: melt on a 10° face / smooth-shelf melt", fontsize=7)
ax.set_ylabel("roughness gain $G$ = downstream / seeded rms relief", fontsize=7)

panel_label(ax, "b", x=-0.07); panel_label(sa, "a", x=-0.03)

# b (Dec 20): melt against slope of the named processes (was four insets in a). The old b, rms relief along
# the shelf, is Extended Data (ed_lines.py, panel a); pre-change scripts in /tmp/bk_thin/
sx = fig.add_axes([0.72, 0.60 * K, 0.25, 0.36 * K])
for v, lab, *_ in NAMED:
    cur = slope_curve(v)
    if cur is None: continue
    th, mm = cur; sx.plot(th, mm, color=COL[v], lw=1.3)
    sx.plot(10, np.interp(10, th, mm), "o", ms=4, color=COL[v], mec="white", mew=0.6, zorder=5)   # C10
    t = {"shear": "shear", "plume": "plume-driven", "conv": "sin$^{2/3}$", "theta": "convective\nterm"}[v]
    pos = {"shear": (14.7, 1.05, "right", "bottom"), "plume": (14.7, 2.25, "right", "top"),
           "conv": (7.6, 3.75, "left", "top"), "theta": (3.3, 3.97, "right", "top")}[v]
    sx.text(pos[0], pos[1], t, fontsize=5.8, color=COL[v], ha=pos[2], va=pos[3])
# 10 deg: where C10 is read; shaded: slopes of the smooth shelf (0.3 to 4 deg), where the sign is decided
sx.axvspan(0.3, 4.0, color="#e9e9e9", lw=0, zorder=0)
sx.text(2.15, 0.08, "shelf\nslopes", fontsize=5.4, color=MUTED, ha="center", va="bottom", linespacing=1.0)
sx.axvline(10, color=INK, lw=0.9, ls="--", zorder=1)
sx.set_xlim(0, 15); sx.set_ylim(0.0, 4.0); sx.set_yticks([0, 1, 2, 3, 4]); sx.set_xticks([0, 5, 10, 15]); sx.tick_params(labelsize=6, length=2)
sx.set_xlabel("interface slope (\u00b0)", fontsize=6.5, labelpad=1)
sx.set_ylabel("melt / smooth-shelf melt", fontsize=6.5)
sx.text(10.35, 0.88, "$C_{10}$ read here:\nmelt on a 10\u00b0 face", ha="left", fontsize=6.2, color=INK, va="top",
        fontweight="semibold", linespacing=1.1)
for s_ in ("top", "right"): sx.spines[s_].set_visible(False)
panel_label(sx, "c", x=-0.2, y=1.0)


# c: mean melt enhancement (compact horizontal bars)
cx = fig.add_axes([0.835, 0.12 * K, 0.135, 0.33 * K])
# shear and convective-shear with tidal u* give the same base and the same mean melt (0.999), so one row
order = [v for v in ["convA", "convP", "shear", "plume", "conv", "theta", "dnsF"] if sel(R, "ens", "base", v)]
NAME = dict({v: MF.SH2(SH[v]) for v in order}, shear="Shear; conv.-shear, tidal $u_*$", plume="Plume-driven")
for i, v in enumerate(order):
    e = ms(sel(R, "ens", "base", v), "enh")[0]
    cx.barh(i, e - 1, left=1, color=COL[v], height=0.6, alpha=0.85)
    cx.text(max(e, 1.0) + 0.08, i, "1.0, no change" if abs(e - 1) < 0.01 else f"{e:.2g}", fontsize=6, va="center", color=INK)
cx.set_yticks(range(len(order))); cx.set_yticklabels([NAME[v] for v in order], fontsize=6)
cx.axvline(1, color=INK, lw=0.7); cx.set_xlim(0.9, 6.4); cx.set_xticks([1, 2, 3, 4, 5, 6]); cx.tick_params(labelsize=6, length=2)
cx.tick_params(axis="y", length=0)
cx.set_xlabel("mean melt / melt of the\nsame shelf kept smooth", fontsize=6.5)
cx.text(-0.62, 1.04, "Rougher base, more melt\n(same ocean forcing)", transform=cx.transAxes, fontsize=6.8,
        fontweight="semibold", color=INK, va="bottom", linespacing=1.1)
for s_ in ("top", "right"): cx.spines[s_].set_visible(False)
panel_label(cx, "d", x=-0.85, y=1.04)
F.OUT = "figs"; save(fig, "Fig3_contrast")
