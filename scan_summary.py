"""Summarize threshold_scans.py output: the C10 at which G crosses 1 for each scan (seed-mean G, linear
interpolation in log G against C10), the u* scan, and the corrected one-at-a-time creep row.
Usage: python3 scan_summary.py  -> prints and writes scan_summary.txt"""
import glob, os, pickle, collections
import numpy as np

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_scans")
R = []
for f in sorted(glob.glob(os.path.join(RES, "*.npz"))):
    z = np.load(f, allow_pickle=False); m = pickle.loads(z["meta"].tobytes())
    m.update(G=float(z["G"]), mbar=float(z["mbar"]), thinmax=float(z["thinmax"])); R.append(m)


def crossing(pts):
    """pts: (C10, mean G) sorted by C10. Return the C10 where log G crosses 0, or a bound."""
    pts = sorted(pts)
    for (c1, g1), (c2, g2) in zip(pts, pts[1:]):
        if (g1 - 1) * (g2 - 1) <= 0 and g1 != g2:
            l1, l2 = np.log(g1), np.log(g2)
            return c1 + (c2 - c1) * (0 - l1) / (l2 - l1), "interp"
    if all(g > 1 for _, g in pts): return pts[0][0], "below"     # roughens at every offset: crossing < first C10
    if all(g < 1 for _, g in pts): return pts[-1][0], "above"
    return np.nan, "?"


out = []
P = lambda s="": out.append(s)
P("Threshold scans (offset-linear family, 2 km domain, two seeds; G = seed mean)")
P(f"{'scan':10s} {'crossing C10':>13s}   C10 : G (seed range) for each offset a")
groups = collections.defaultdict(lambda: collections.defaultdict(list))
for r in R:
    if r["group"].startswith("scan "): groups[r["group"][5:]][r["label"]].append(r)
base_c = None
for scan in ["base", "dTdz0", "strain", "eta1e15", "smooth10", "smooth20", "U300", "U3000"]:
    if scan not in groups: continue
    pts, txt = [], []
    for a, rs in sorted(groups[scan].items(), key=lambda t: -float(t[0])):
        G = [r["G"] for r in rs]; C = np.mean([r["C10"] for r in rs])
        pts.append((C, np.mean(G))); txt.append(f"{C:.2f}:{np.mean(G):.2f}({min(G):.2f}-{max(G):.2f},n={len(G)})")
    c, kind = crossing(pts)
    if scan == "base": base_c = c
    lab = {"interp": f"{c:.3f}", "below": f"< {c:.2f}", "above": f"> {c:.2f}", "?": "n/a"}[kind]
    rel = f"  ({(c / base_c - 1) * 100:+.0f}% of C10-1 shift: {(c - 1) / (base_c - 1):.2f}x)" if base_c and kind == "interp" and scan != "base" else ""
    P(f"{scan:10s} {lab:>13s}{rel}")
    P("           " + "  ".join(txt))
P()
P("Convective-shear melt, tidal u* scaled (2 km domain, two seeds)")
for r in sorted({r["label"] for r in R if r["group"] == "dns u*"}, key=float):
    rs = [x for x in R if x["group"] == "dns u*" and x["label"] == r]
    G = [x["G"] for x in rs]
    P(f"  u* x {r:5s}  C10 = {np.mean([x['C10'] for x in rs]):.2f}   G = {np.mean(G):.2f} ({min(G):.2f} to {max(G):.2f})")
P()
P("One-at-a-time creep row, corrected density (2 km domain, two seeds); oat base = no creep")
for v in ("shear", "conv", "plume", "dnsF"):
    row = []
    for lab, grp in (("none", "oat base"), ("1e+14", "creep closure"), ("1e+15", "creep closure"), ("1e+16", "creep closure")):
        rs = [x for x in R if x["group"] == grp and x["variant"] == v and (grp == "oat base" or x["label"] == lab)]
        if rs: row.append(f"{lab}: G={np.mean([x['G'] for x in rs]):.2f} Hmin/H={1 - np.mean([x['thinmax'] for x in rs]):.2f}")
    P(f"  {v:6s} " + " | ".join(row))
txt = "\n".join(out)
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "scan_summary.txt"), "w").write(txt + "\n")
print(txt)
