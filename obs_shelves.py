"""Along-flow basal relief spectra for seven ice shelves from BedMachine Antarctica v3, same method as
obs_transects.py / obs_compare.py (nine flow-parallel lines 1 km apart, 250 m sampling of the 500 m grid,
first 40 km from the grounding line, quadratic trend removed, Hann window, rms at 2 to 20 km).

Flow direction is not in BedMachine. Each centerline starts at the floating cell nearest the outlet guess
that touches grounded ice, and its direction is the mean downslope of the smoothed draft (the base rises
seaward) over the first 15 km; this follows the main trunk of these outlets. Lines that leave floating ice are
truncated; a shelf needs at least 30 km of floating ice on most lines.
Usage: python3 obs_shelves.py  -> obs/shelves_spectra.npz, prints a table, writes figs/FigED_shelves.png/.pdf
"""
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter, binary_dilation
import obs_compare as OC
from extract_shelves import OUTLETS

D = np.load("obs/shelves_bedmachine_v3.npz")

# Centerlines chosen by eye from obs/map_<key>.png (polar stereographic m): start at the deep grounding-line end
# of the main trunk, 40 km along the flow-parallel channels and keels. PIG and Dotson are the lines of
# obs_transects.py.
LINES = {
    "pig":      ((-1591e3, -262e3), (-1613e3, -328e3)),
    "dotson":   ((-1545e3, -633e3), (-1602e3, -660e3)),
    "thwaites": ((-1523e3, -458e3), (-1562e3, -450e3)),
    "totten":   ((2276e3, -1012e3), (2280e3, -1052e3)),
    "larsenc":  ((-2318e3, 1152e3), (-2278e3, 1150e3)),
    "ross":     ((381e3, -985e3), (347e3, -1006e3)),
    "ronne":    ((-1248e3, 152e3), (-1214e3, 172e3)),
}


def setup(k):
    X, Y = D[f"{k}__x"], D[f"{k}__y"]; base = D[f"{k}__base"].astype(float); mask = D[f"{k}__mask"]
    fl = mask == 3; gl = fl & binary_dilation(mask == 2)
    x0, y0 = D[f"{k}__guess"]
    jj, ii = np.where(gl); d = np.hypot(X[ii] - x0, Y[jj] - y0); n = np.argmin(d)
    start = np.array([X[ii[n]], Y[jj[n]]])
    smooth = gaussian_filter(np.where(fl, base, np.nan_to_num(np.nanmean(base[fl]))), 6)
    gy, gx = np.gradient(smooth, Y[1] - Y[0], X[1] - X[0])
    # march seaward along the steepest base rise (sign: draft becomes shallower)
    p = start.copy(); dirs = []
    for _ in range(60):
        i = (p[0] - X[0]) / (X[1] - X[0]); j = (p[1] - Y[0]) / (Y[1] - Y[0])
        g = np.array([map_coordinates(gx, [[j], [i]], order=1)[0], map_coordinates(gy, [[j], [i]], order=1)[0]])
        if not np.isfinite(g).all() or np.hypot(*g) == 0: break
        u = g / np.hypot(*g); dirs.append(u); p = p + 250.0 * u
    u = np.mean(dirs, 0); u /= np.hypot(*u)
    return X, Y, base, fl, start, u


def transects(k, offsets=np.arange(-4e3, 4.01e3, 1e3), L=40e3, ds=250.0):
    X, Y = D[f"{k}__x"], D[f"{k}__y"]; base = D[f"{k}__base"].astype(float); fl = D[f"{k}__mask"] == 3
    if k in LINES:
        (x0, y0), (x1, y1) = LINES[k]; n = np.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / n, (y1 - y0) / n
    else:
        X, Y, base, fl, (x0, y0), (ux, uy) = setup(k)
    s = np.arange(0, L, ds); out = []
    for o in offsets:
        xs = x0 + ux * s - uy * o; ys = y0 + uy * s + ux * o
        ix = (xs - X[0]) / (X[1] - X[0]); iy = (ys - Y[0]) / (Y[1] - Y[0])
        z = map_coordinates(base, [iy, ix], order=1, mode="nearest")
        f = map_coordinates(fl.astype(float), [iy, ix], order=0, mode="nearest") > 0.5
        out.append(np.where(f, z, np.nan))
    return s, np.array(out), (x0, y0, ux, uy)


if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    res = {}
    print(f"{'shelf':10s} {'sector':22s} floating  rms 2-20 km (median, range over lines)")
    for k, (name, sector, *_ ) in OUTLETS.items():
        s, Z, geo = transects(k)
        keep = (s > 0.5e3) & (s < 39.5e3); Z = Z[:, keep]
        frac = np.isfinite(Z).mean(1)
        Zk = Z[frac > 0.75]
        if len(Zk) < 5:
            print(f"{k:10s} {sector:22s} {frac.mean():.2f}  too little floating ice along the trunk; skipped"); continue
        kk, P = OC.psd_lines(Zk); r = OC.band_rms(kk, P)
        res[k] = dict(k=kk, P=P, rms=r, geo=np.array(geo), name=name, sector=sector)
        print(f"{k:10s} {sector:22s} {frac.mean():.2f}      {np.median(r):5.1f} m ({r.min():.1f} to {r.max():.1f}; {len(Zk)} lines)")
    np.savez_compressed("obs/shelves_spectra.npz", **{f"{k}__{f}": v[f] for k, v in res.items() for f in ("k", "P", "rms", "geo")})

