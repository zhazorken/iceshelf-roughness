"""Incision against GL crevasse height (old Fig. 6b), now in Extended Data (ed_lines.py).
exec'd from fig_vuln_v2.py when PART == "height"; expects fig, V, seed, COL, INK, GRID, AXPOS."""
# ---------------------------------------------------------------- b
bx = fig.add_axes(AXPOS); H = [40, 120, 250]
NB = dict(conv="sin$^{2/3}$ convection", dnsF="Conv.-shear + flat strat.", plume="Plume-driven",
          dnsQ="Conv.-shear, quiet water", shear="Shear melt")
for k in ("conv", "dnsF", "plume", "dnsQ", "shear"):
    yv = [np.mean([v[2] for v in V[(f"{h}s", k)]]) if (f"{h}s", k) in V else np.nan for h in H]
    bx.plot(H, yv, color=COL[k], ms=2.8, lw=1.1, label=NB[k],
            ls="--" if k == "dnsQ" else "-", marker="o")          # quiet water lies on shear melt: dashed so both show
bx.plot(H, [seed[h] for h in H], ":", color=INK, lw=0.9, label="seeded")
bx.legend(loc="upper left", fontsize=5.2, handlelength=1.6, borderaxespad=0.3, labelspacing=0.3)
bx.set_xlabel("GL crevasse height (m)"); bx.set_ylabel("deepest incision / ice thickness")
bx.set_xticks(H); bx.set_xlim(25, 262); bx.set_ylim(0, 0.95); bx.grid(color=GRID, lw=0.4)


