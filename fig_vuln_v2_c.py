"""Panel b (was c) of Fig. 6 (exec'd from fig_vuln_v2.py): surface-crevasse depth that cuts through 1% of columns,
dot per run with its value, line back to the seeded base (dotted)."""
cx = fig.add_subplot(gs[1])
CR = [k for k in ("shear", "dns", "dnsQ", "convA", "plume", "dnsF", "conv", "convF", "theta") if (k, False) in res]
vals = sorted(((d01(res[(k, False)]), k) for k in CR), key=lambda v: -v[0])
s40 = d01(res[("seed40", False)])
NC = dict(F.SHORT, shear="Shear", dns="Conv.-shear, tidal", dnsQ="Conv.-shear, quiet", theta="Conv. term only",
          conv="sin$^{2/3}$", plume="Plume-driven", dnsF="Conv.-shear + flat", convF="sin$^{2/3}$ + flat",
          convA="sin$^{2/3}$ + aging ponds")
for i, (v, k) in enumerate(vals):
    cx.plot([v, s40], [i, i], color=COL[k], lw=1.0, alpha=0.6)
    cx.plot(v, i, "o", ms=4.6, color=COL[k], mec="white", mew=0.5, zorder=3)
    right = v > s40 + 0.005                          # beside the dot, on the side away from the seeded line
    cx.text(v + (0.025 if right else -0.025), i, f"{v:.2f}", fontsize=5.8, ha="left" if right else "right",
            va="center", color=INK)
cx.axvline(s40, color=INK, ls=":", lw=0.9)
cx.set_yticks(range(len(vals))); cx.set_yticklabels([NC[k] for _, k in vals], fontsize=6)
for t, (_, k) in zip(cx.get_yticklabels(), vals): t.set_color(COL[k])
cx.set_ylim(len(vals) - 0.4, -0.9); cx.set_xlim(0.2, 1.04); cx.tick_params(axis="y", length=0)
cx.set_xlabel("surface-crevasse depth that cuts\nthrough 1% of columns, $d/H$"); cx.grid(axis="x", color=GRID, lw=0.4)

cx.text(s40 - 0.015, len(vals) - 0.55, "seeded", fontsize=5.6, ha="right", va="center", color=INK)
# reader aid: lower d/H = shallower surface crevasses cut through, i.e. ocean-driven basal incision matters more
cx.annotate("", xy=(0.0, 1.025), xytext=(0.62, 1.025), xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7))
cx.text(0.0, 1.05, "lower: ocean-driven basal incision matters more", transform=cx.transAxes, fontsize=5.8,
        ha="left", va="bottom", color=INK)
cx.text(-0.80, 1.06, "b", transform=cx.transAxes, fontsize=9, fontweight="bold")
F.OUT = "figs"; save(fig, "Fig_vulnerability")
for v, k in vals: print(k, round(v, 2))
