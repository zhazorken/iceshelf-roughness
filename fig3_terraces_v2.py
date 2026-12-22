"""Fig. 3 redesign (Dec 2026). a: melt against slope; b: terrace close-up coloured by slope (walls and level
terraces labelled); c: regime map of profiles (each cell of the u*_a x pooling-depth grid shows that run's
relief, terrace cells outlined), replacing the old coloured grid and the separate profile panel; d: length
scales. Usage: python3 fig3_terraces_v2.py -> figs/Fig5_terraces.pdf/.png"""
import pickle, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
import figures as F
from figures import save, panel_label, INK, MUTED
import fig3_parts as P

res = [r for r in pickle.load(open("oned/regime_z.pkl", "rb")) if "tag" not in r[0]]
D = {(k["mo_ua"], k["pool_h"]): m for k, m in res}
for m in D.values(): m["reg"] = P.regime(m)
uas = sorted({k[0] for k in D}); phs = sorted({k[1] for k in D})

fig = plt.figure(figsize=(7.2, 6.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.5], hspace=0.45, wspace=0.42)
ax = fig.add_subplot(gs[0, 0]); P.panel_melt(ax, INK); panel_label(ax, "a")

# b: terrace close-up
ax = fig.add_subplot(gs[0, 1:])
m = D[(3e-4, 1.0)]; x = m["x"] / 1e3; s = (x > 4.4) & (x < 6.4); xs = x[s]; zb = m["zb"][s]
z = zb - zb.min(); sl = np.degrees(np.arctan(np.gradient(zb, (x[1] - x[0]) * 1e3)))
ax.fill_between(xs, z, z.max() + 30, color="#e9f2f7", lw=0, zorder=0)
ax.fill_between(xs, -20, z, color="#c9e1e6", lw=0, zorder=0)
pts = np.array([xs, z]).T.reshape(-1, 1, 2); seg = np.concatenate([pts[:-1], pts[1:]], axis=1)
lc = LineCollection(seg, cmap="magma_r", norm=plt.Normalize(0, 45), lw=2.4); lc.set_array(np.clip(sl[:-1], 0, 45)); ax.add_collection(lc)
ax.text(0.012, 0.93, "ice", transform=ax.transAxes, fontsize=6.5, color=MUTED, va="top")
ax.text(0.988, 0.06, "ocean (meltwater pooled under each step corner)", transform=ax.transAxes, fontsize=6, color=MUTED, ha="right")
ax.annotate("", xy=(0.25, 0.905), xytext=(0.17, 0.905), xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK, mutation_scale=7))
ax.text(0.16, 0.905, "ice flow", transform=ax.transAxes, fontsize=6, color=INK, ha="right", va="center")
ris = np.where(sl > 25)[0]
if len(ris):
    i0 = ris[len(ris) // 2]
    ax.annotate("wall: steep, melts quickly", xy=(xs[i0], z[i0]), xytext=(xs[i0] - 0.30, z[i0] + 42), fontsize=6, ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.7, color=INK))
    tr = np.where((np.abs(sl) < 0.7) & (np.arange(len(sl)) > i0 + 4))[0]
    if len(tr):
        j0 = tr[len(tr) // 4]
        ax.annotate("terrace: level, melts slowly", xy=(xs[j0], z[j0]), xytext=(xs[j0] + 0.17, z[j0] - 72), fontsize=6,
                    ha="center", arrowprops=dict(arrowstyle="->", lw=0.7, color=INK))
ax.set_xlim(xs[0], xs[-1]); ax.set_ylim(-20, z.max() + 30)
ax.set_xlabel("distance from GL (km)"); ax.set_ylabel("height above lowest point (m)")

cb = fig.colorbar(lc, ax=ax, fraction=0.025, pad=0.012); cb.set_label("slope (°)", fontsize=6); cb.ax.tick_params(labelsize=5.5)
panel_label(ax, "b")

# c: regime map of profiles
ax = fig.add_subplot(gs[1, :2])
for i, ua in enumerate(uas):
    for j, ph in enumerate(phs):
        mm = D.get((ua, ph))
        if mm is None: continue
        reg = mm["reg"]; c = P.RC[reg]
        if reg != "smooth": ax.add_patch(Rectangle((i - 0.5, j - 0.5), 1, 1, fc=c, alpha=0.25 if reg == "terraces" else 0.08, lw=0))
        if reg == "terraces": ax.add_patch(Rectangle((i - 0.47, j - 0.47), 0.94, 0.94, fc="none", ec=c, lw=1.3))
        xx = mm["x"] / 1e3; s_ = (xx > 4.5) & (xx < 6.5); xx = xx[s_]; zz = mm["zb"][s_] - mm["zb"][s_][0]
        # keep the 4 deg base slope so level terraces read as flat steps (2 km rise = 140 m)
        ax.plot(i - 0.44 + 0.88 * (xx - 4.5) / 2.0, j - 0.40 + np.clip(zz / 175.0, -0.05, 0.85), color=c, lw=0.8)
        ax.text(i + 0.46, j - 0.46, f"{mm['rms']:.0f} m", fontsize=5.0, color=MUTED, ha="right", va="bottom")
ax.set_xlim(-0.5, len(uas) - 0.5); ax.set_ylim(-0.5, len(phs) - 0.5)
ax.set_xticks(range(len(uas))); ax.set_xticklabels([f"{u*1e3:g}" for u in uas])
ax.set_yticks(range(len(phs))); ax.set_yticklabels([f"{p:g}" for p in phs]); ax.tick_params(length=0)
for s_ in ax.spines.values(): s_.set_visible(False)
ax.set_xlabel("ambient friction velocity $u_{*a}$ (mm s$^{-1}$)"); ax.set_ylabel("pooling depth scale $h$ (m)")

for k, c in P.RC.items(): ax.plot([], [], "s", color=c, ms=6, alpha=0.7, label=k)
ax.legend(fontsize=6, loc="lower right", bbox_to_anchor=(1.0, 1.06), ncol=3, frameon=False, handletextpad=0.3)
panel_label(ax, "c")

ax = fig.add_subplot(gs[1, 2]); P.panel_scales(ax, pickle.load(open("oned/scales_z.pkl", "rb")), INK, MUTED); panel_label(ax, "d")
F.OUT = "figs"; save(fig, "Fig5_terraces")
