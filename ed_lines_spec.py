"""Spectra panel of the old Fig. 5c (observed shelves vs two model steps), now in Extended Data (ed_lines.py).
exec'd from fig4_shelves.py when PART == "spec"; expects fig, OBS, MOD, SHOW, PROF, logbin, OC, FS, AXPOS."""
# c: spectra
ax = fig.add_axes(AXPOS)
ax.axvspan(1 / 20000, 1 / 2000, color="#f2f2f2", zorder=0, lw=0)
for k, c, ls in SHOW:
    o = OBS[k]; mk = o["k"] <= OC.KMAX
    ax.loglog(*logbin(o["k"][mk], o["P"][:, mk].mean(0)), color=c, lw=2.0, ls=ls, label=o["name"] + " (observed)")
for k_ in PROF:
    d = MOD[k_]; mk = d["k"] <= OC.KMAX
    ax.loglog(*logbin(d["k"][mk], d["P"][:, mk].mean(0)), color=d["c"], lw=1.4, label="model: " + d["lab"])
ax.set_xlabel("along-flow wavenumber (cycles m$^{-1}$)", fontsize=FS); ax.set_ylabel("PSD (m$^2$ per cycle m$^{-1}$)", fontsize=FS)
ax.grid(color=GRID, lw=0.4, which="major"); ax.tick_params(labelsize=6)
sec = ax.secondary_xaxis("top", functions=(lambda k: 1 / np.maximum(k, 1e-9), lambda l: 1 / np.maximum(l, 1e-9)))
sec.set_xlabel("wavelength (m)", fontsize=6); sec.tick_params(labelsize=6)
ax.legend(fontsize=5.6, loc="lower left", frameon=False, handlelength=2.2, labelspacing=0.25)



