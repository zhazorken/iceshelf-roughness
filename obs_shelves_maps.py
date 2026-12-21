"""Draw each BedMachine window (floating base coloured, grounded ice grey, 25 km grid) so flow-parallel
transect start/end points can be chosen by eye. Optional overlay of LINES from obs_shelves.py.
Usage: python3 obs_shelves_maps.py [key ...]  -> obs/map_<key>.png"""
import sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

D = np.load("obs/shelves_bedmachine_v3.npz")
try:
    from obs_shelves import LINES
except Exception:
    LINES = {}
keys = sys.argv[1:] or sorted({k.split("__")[0] for k in D.files})
for k in keys:
    X, Y = D[f"{k}__x"] / 1e3, D[f"{k}__y"] / 1e3; b = D[f"{k}__base"].astype(float); m = D[f"{k}__mask"]
    fl = m == 3
    vals = b[fl]; lo, hi = (np.percentile(vals, 2), np.percentile(vals, 98)) if fl.any() else (-1000, 0)
    fig, ax = plt.subplots(figsize=(7, 7))
    ext = [X.min(), X.max(), Y.min(), Y.max()]
    flipy = Y[1] < Y[0]
    img = lambda a: a[::-1] if flipy else a      # imshow wants rows from bottom (origin lower)
    ax.imshow(img(np.where(m == 2, 1.0, np.nan)), extent=ext, origin="lower", cmap="Greys", vmin=0, vmax=3)
    im = ax.imshow(img(np.where(fl, b, np.nan)), extent=ext, origin="lower", cmap="viridis", vmin=lo, vmax=hi)
    ax.set_xticks(np.arange(np.ceil(X.min() / 25) * 25, X.max(), 25)); ax.set_yticks(np.arange(np.ceil(Y.min() / 25) * 25, Y.max(), 25))
    ax.grid(color="w", lw=0.4, alpha=0.6); ax.tick_params(labelsize=6, rotation=0)
    plt.setp(ax.get_xticklabels(), rotation=90)
    if k in LINES:
        (x0, y0), (x1, y1) = LINES[k]; ax.plot([x0 / 1e3, x1 / 1e3], [y0 / 1e3, y1 / 1e3], "r-", lw=1.5); ax.plot(x0 / 1e3, y0 / 1e3, "ro", ms=4)
    fig.colorbar(im, ax=ax, shrink=0.7, label="base elevation (m)"); ax.set_title(k)
    fig.savefig(f"obs/map_{k}.png", dpi=90, bbox_inches="tight"); plt.close(fig)
    print("wrote", k)
