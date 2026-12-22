"""Panels c and d of the Fig. 4 redesign (exec'd from fig4_shelves_b.py)."""
# c (Dec 20): spectra moved to Extended Data (ed_lines_spec.py, via ed_lines.py)

# d: rms ladder, observed shelves on top, model steps below
ax = fig.add_axes([0.30, 0.07, 0.34, 0.36])
obs_order = sorted([k for k in OBS if k not in ("thwaites", "ross")], key=lambda k: np.median(OBS[k]["rms"]))
# Dec 21: bottom group = two pond variants of step 4 (outlined, hatched); gap; four cumulative steps (solid blue ramp)
yl, yt, yc = [], [], []
ROWS = [(k_, i) for i, k_ in enumerate(VARS[::-1])]
ROWS += [(k_, len(VARS) + 0.7 + i) for i, k_ in enumerate(STEPS[::-1])]
for k_, i in ROWS:
    d = MOD[k_]
    if k_ in VARS:
        ax.barh(i, d["rms"], color="white", height=0.62, ec=d["c"], lw=0.9, hatch="////")
    else:
        ax.barh(i, d["rms"], color=d["c"], height=0.62, lw=0)
    ax.plot([d["lo"], d["hi"]], [i, i], color=INK, lw=0.8)
    yl.append(i); yt.append(d["lab"]); yc.append(INK)
ytop = len(VARS) + 0.7 + len(STEPS) - 1
if VARS: ax.plot([-0.5, 40], [len(VARS) - 0.15] * 2, color=GRID, lw=0.6, ls=":", clip_on=False)
y0 = ytop + 1.8
ax.axhline(y0 - 0.9, color=GRID, lw=0.8)
for j, k in enumerate(obs_order):
    yy = y0 + j; r = OBS[k]["rms"]; q1, med, q3 = np.percentile(r, [25, 50, 75])
    ax.plot([q1, q3], [yy, yy], color=INK, lw=0.8)
    oc = OBSCOL.get(k, INK)
    ax.plot(med, yy, "o", ms=4.5 if k in OBSCOL else 4, color=oc, mfc=oc if OBS[k]["warm"] else "white", mew=1.0)
    yl.append(yy); yt.append(OBS[k]["name"]); yc.append(oc)
    if k == "pig": PIG_RMS = med
ax.set_yticks(yl); ax.set_yticklabels(yt, fontsize=6)
for t, c in zip(ax.get_yticklabels(), yc): t.set_color(c)
ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", labelsize=6, length=2)
ax.set_xlabel("rms relief, 2 to 20 km wavelengths (m)", fontsize=FS)
ax.set_xlim(0, 40); ax.set_ylim(-0.6, y0 + len(obs_order) - 0.4); ax.grid(axis="x", color=GRID, lw=0.4)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax.text(39.5, y0 + 2.2, "observed\n\u25cf warm cavity\n\u25cb cold cavity", fontsize=5.8, ha="right", va="top", color=INK)
ax.text(39.5, ytop + 0.35, f"model steps 1\u2013{len(STEPS)}: each adds\na mechanism to all before it", fontsize=5.6,
        ha="right", va="top", color=INK, linespacing=1.1)

panel_label(ax, "c", x=-0.62, y=1.02)
F.OUT = "figs"; save(fig, "Fig_pineisland")
for k in obs_order: print(f"{OBS[k]['name']:12s} {np.median(OBS[k]['rms']):5.1f} m")
for k_ in STEPS + VARS: print(f"{MOD[k_]['lab']:36s} {MOD[k_]['rms']:5.1f} ({MOD[k_]['lo']:.0f}-{MOD[k_]['hi']:.0f})")
