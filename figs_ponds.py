"""Extended Data / SI figure: meltwater retained in closed basins heals the base."""
import pickle, numpy as np, matplotlib.pyplot as plt
import figures as F, main_figs as MF
from figures import save, panel_label, INK, MUTED, GRID, COL, sel, ms

def fig_ponds(R):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.55))
    ax = axs[0]
    rows = [("shear", "Shear", "#0072b2", None), ("dns", "Convective-shear, tidal $u_*$", "#e69f00", None),
            ("plume", "Plume-driven", "#009e73", None), ("conv", "sin$^{2/3}$ convection", "#d55e00", "convP")]
    for i, (v, lab, c, pv) in enumerate(rows[::-1]):
        g0 = ms(sel(R, "ens", "base", v), "G")[0]; ga = ms(sel(R, "ens", "base", v + "A"), "G")
        ax.plot([ga[0], g0], [i, i], color=c, lw=1.0, alpha=0.5)
        ax.plot(g0, i, "o", ms=6, mfc="white", mec=c, mew=1.3)
        ax.plot(ga[0], i, "D", ms=5.5, color=c, mec="white", mew=0.5)
        if pv: ax.plot(ms(sel(R, "ens", "base", pv), "G")[0], i, "s", ms=5, color=c, mec="white", mew=0.5)
    ax.axvline(1, color=INK, lw=0.7)
    ax.text(1.05, 3.45, "roughens →", fontsize=6, color=MUTED); ax.text(0.95, 3.45, "← smooths", fontsize=6, color=MUTED, ha="right")
    ax.set_xscale("log"); ax.set_xlim(0.2, 6); ax.set_xticks([0.25, 0.5, 1, 2, 4]); ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows[::-1]], fontsize=6.5)
    for t, r in zip(ax.get_yticklabels(), rows[::-1]): t.set_color(r[2])
    ax.set_ylim(-0.7, 3.9); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.4); ax.set_xlabel("roughness gain $G$")
    for mk, kw, lab in (("o", dict(mfc="white", mec=INK, mew=1.2), "no ponds"), ("s", dict(color=INK), "fixed-depth pooling"),
                        ("D", dict(color=INK), "aging ponds, all meltwater kept")):
        ax.plot([], [], mk, ms=5, label=lab, **kw)
    ax.legend(fontsize=5.8, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, handletextpad=0.3, columnspacing=0.8)
    panel_label(ax, "a", x=-0.55)
    ax = axs[1]
    fr = [0.003, 0.01, 0.03, 0.1]
    G = [pickle.load(open(f"results_coarse/prod_convA_prod{f:g}_Ly4000_dx20.pkl", "rb"))["G"] for f in fr]
    g0 = [r["G"] for r in sel(R, "ens", "base", "conv") if r["seed"] == 1][0]
    g1 = [r["G"] for r in sel(R, "ens", "base", "convA") if r["seed"] == 1][0]
    x = [0.001] + fr + [1.0]; y = [g0] + G + [g1]
    ax.plot(x, y, "-o", color="#d55e00", ms=4, lw=1.1)
    ax.plot(0.03, G[2], "o", ms=9, mfc="none", mec=INK, mew=0.9)
    ax.annotate("Fig. 1c case", (0.03, G[2]), textcoords="offset points", xytext=(6, 8), fontsize=6, color=INK)
    ax.axhline(1, color=INK, lw=0.7)
    ax.set_xscale("log"); ax.set_xticks([0.001, 0.01, 0.1, 1]); ax.set_xticklabels(["none", "1%", "10%", "100%"]); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("meltwater kept in closed basins"); ax.set_ylabel("roughness gain $G$")
    ax.grid(color=GRID, lw=0.4); ax.set_ylim(0, 2.7)
    ax.set_title("sin$^{2/3}$ convection, 40 m crevasses", fontsize=6.5, loc="left"); panel_label(ax, "b", x=-0.22)
    save(fig, "FigS10_agingponds")

if __name__ == "__main__":
    fig_ponds(F.load(["results_ed"]))
