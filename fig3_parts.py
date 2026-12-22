"""Shared pieces for the Fig. 3 redesign (same definitions as fig5_terraces.py, importable)."""
import numpy as np
SPY = 3.15576e7; GP, KAP, SCD = 9.81 * 7.8e-4 * 34, 0.4, 0.05
UC = 2.97e-3
from figures import REGIME_COL as RC


def mo(m0, sth, ua, gD=0.01, delta=0.2, smin=0.01):
    cth = np.sqrt(1 - sth ** 2); m = m0; us = np.sqrt(ua ** 2 + SCD ** 2 * gD * sth)
    for _ in range(200):
        L = us ** 3 / (KAP * GP * max(m, 1e-14) * max(cth, 1e-6)); m = 0.5 * m + 0.5 * m0 * (smin + (1 - smin) / (1 + 5 * delta / L))
    return m


def regime(m):
    return "smooth" if m["rms"] < 2.5 else ("terraces" if (abs(m["tilt"]) < 1.0 and m["back"] < 0.1) else "sawtooth")


def detrended(m, x0, x1):
    x = m["x"] / 1e3; s = (x > x0) & (x < x1)
    return x[s], m["zb"][s] - np.polyval(np.polyfit(x[s], m["zb"][s], 1), x[s])


def panel_melt(ax, INK):
    ang = np.r_[0, np.logspace(-1, np.log10(90), 80)]
    for ua, c, t, xy in ((3e-4, RC["terraces"], "weak current,\n0.3 mm s$^{-1}$:\nflat ice barely melts", (0.12, 0.30)),
                         (1e-3, "#7fcab3", "1 mm s$^{-1}$", (0.12, 0.66)),
                         (2e-3, RC["smooth"], "tidal, 2 mm s$^{-1}$", (0.12, 0.88))):
        f0 = lambda a: max(a / 90, ua / UC)
        ax.plot(ang, [mo(30 * f0(a) / SPY, np.sin(np.deg2rad(a)), ua) * SPY / 30 for a in ang], color=c,
                lw=1.0 if ua == 1e-3 else 1.4)
        if ua == 3e-4: ax.plot(ang, [f0(a) for a in ang], ":", color=c, lw=0.9)
        ax.text(*xy, t, fontsize=6, color=c, linespacing=1.0)
    ax.annotate("no stability\nclosure", xy=(20, 0.24), xytext=(2.5, 0.55), fontsize=5.8, color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", lw=0.5, color=INK))
    ax.set_xscale("symlog", linthresh=1); ax.set_xlim(0, 90); ax.set_ylim(0, 1.25); ax.set_yticks([0, 0.5, 1.0])
    ax.set_xticks([0, 1, 10, 90]); ax.set_xticklabels(["0", "1", "10", "90"])
    ax.set_xlabel("interface slope (°)"); ax.set_ylabel("melt / wall melt")



def panel_scales(ax, sc, INK, MUTED):
    from matplotlib.patches import Rectangle
    hh = np.linspace(1, 80, 50)
    for a, ls in ((4, "-"), (8, "--")): ax.plot(hh, hh / np.tan(np.deg2rad(a)), ls, color=MUTED, lw=0.8)
    ax.text(30, 30 / np.tan(np.deg2rad(4)) + 12, "$h\\cot4°$", fontsize=5.8, color=MUTED, ha="right")
    ax.text(56, 245, "$h\\cot8°$", fontsize=5.8, color=MUTED, ha="left", va="top")
    ax.add_patch(Rectangle((5, 100), 45, 520, fc="#d9d9d9", ec="none", alpha=0.6))
    ax.text(48, 140, "Pine Island\nterraces", fontsize=5.6, ha="right", va="bottom", color=INK)
    c = RC["terraces"]
    for kw, mm in sc:
        if "U" in kw or kw.get("alpha") not in (4.0, 8.0): continue      # 4 and 8 degree bases only
        mk = "o" if kw["alpha"] == 4.0 else "s"
        for key in ("near", "far"):
            h, L, n = mm[key]
            if np.isfinite(h) and np.isfinite(L): ax.plot(h, L, mk, color=c, ms=3.8, mfc=c if key == "far" else "white")
    for kw, mm in sc:
        if "U" not in kw: continue                                        # 4 deg base, half and 2.5x melt rate
        for key in ("near", "far"):
            h, L, n = mm[key]
            if np.isfinite(h) and np.isfinite(L): ax.plot(h, L, "^", color="#8f8f8f", ms=3.4, mfc="#8f8f8f" if key == "far" else "white")
    ax.plot([], [], "o", color=c, ms=3.8, label="4° base"); ax.plot([], [], "s", color=c, ms=3.8, label="8° base")
    ax.plot([], [], "^", color="#8f8f8f", ms=3.4, label="4°, melt ×0.5 or ×2.5")
    ax.plot([], [], "o", color=INK, mfc="white", ms=3.8, label="1 to 3 km from GL")
    ax.plot([], [], "o", color=INK, ms=3.8, label="4.5 to 7.5 km")
    ax.set_xlim(0, 66); ax.set_ylim(0, 620); ax.set_xlabel("step height (m)"); ax.set_ylabel("terrace width (m)")
    ax.legend(fontsize=5.6, loc="lower right", bbox_to_anchor=(1.06, 1.03), ncol=2, handlelength=1.0,
              handletextpad=0.4, columnspacing=0.8, borderaxespad=0, frameon=False)
