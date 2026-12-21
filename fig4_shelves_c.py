"""Panels c and d of the Fig. 4 redesign (exec'd from fig4_shelves_b.py)."""
# c (Dec 20): spectra moved to Extended Data (ed_lines_spec.py, via ed_lines.py)

# d: rms ladder, observed shelves on top, model steps below
ax = fig.add_axes([0.30, 0.07, 0.34, 0.36])
obs_order = sorted([k for k in OBS if k not in ("thwaites", "ross")], key=lambda k: np.median(OBS[k]["rms"]))
mods = [k_ for k_, *_ in BUILD if k_ in MOD]
yl, yt, yc = [], [], []
for i, k_ in enumerate(mods[::-1]):
    d = MOD[k_]; ax.barh(i, d["rms"], color=d["c"], height=0.62)
    ax.plot([d["lo"], d["hi"]], [i, i], color=INK, lw=0.8)
    yl.append(i); yt.append(d["lab"]); yc.append(INK)
y0 = len(mods) + 0.8
ax.axhline(y0 - 0.9, color=GRID, lw=0.8)
for j, k in enumerate(obs_order):
    yy = y0 + j; r = OBS[k]["rms"]; q1, med, q3 = np.percentile(r, [25, 50, 75])
    ax.plot([q1, q3], [yy, yy], color=INK, lw=0.8)
    ax.plot(med, yy, "o", ms=4, color=INK, mfc=INK if OBS[k]["warm"] else "white", mew=0.9)
    yl.append(yy); yt.append(OBS[k]["name"]); yc.append(INK)
ax.set_yticks(yl); ax.set_yticklabels(yt, fontsize=6)
for t, c in zip(ax.get_yticklabels(), yc): t.set_color(c)
ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", labelsize=6, length=2)
ax.set_xlabel("rms relief, 2 to 20 km wavelengths (m)", fontsize=FS)
ax.set_xlim(0, 40); ax.set_ylim(-0.6, y0 + len(obs_order) - 0.4); ax.grid(axis="x", color=GRID, lw=0.4)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.text(39.5, y0 + 2.2, "observed\n\u25cf warm cavity\n\u25cb cold cavity", fontsize=5.8, ha="right", va="top", color=INK)
ax.text(39.5, len(mods) - 1.6, "model steps\n(3 seeds)", fontsize=5.8, ha="right", va="top", color=INK)

panel_label(ax, "c", x=-0.62, y=1.02)
F.OUT = "figs"; save(fig, "Fig_pineisland")
for k in obs_order: print(f"{OBS[k]['name']:12s} {np.median(OBS[k]['rms']):5.1f} m")
for k_ in mods: print(f"{MOD[k_]['lab']:36s} {MOD[k_]['rms']:5.1f} ({MOD[k_]['lo']:.0f}-{MOD[k_]['hi']:.0f})")
