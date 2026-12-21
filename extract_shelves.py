"""Cut BedMachine Antarctica v3 windows (300 x 300 km, 500 m grid) around seven ice-shelf outlets.
Usage: python3 extract_shelves.py /path/to/BedMachineAntarctica-v3.nc  -> obs/shelves_bedmachine_v3.npz
Each window stores x, y, base (surface - thickness), thickness and mask (3 = floating, 2 = grounded).
Approximate outlet positions (lat, lon) are only a starting point; obs_shelves.py finds the grounding line
and the flow direction from the data and checks that every transect lies on floating ice.
"""
import sys, numpy as np, netCDF4
from pyproj import Transformer

OUTLETS = {   # key: (name, sector/forcing, lat, lon) near the grounding line of the main trunk
    "pig":      ("Pine Island", "Amundsen, warm", -75.10, -100.50),
    "dotson":   ("Dotson", "Amundsen, warm", -74.60, -112.50),
    "thwaites": ("Thwaites", "Amundsen, warm", -75.35, -106.60),
    "totten":   ("Totten", "Sabrina Coast, warm", -67.30, 116.40),
    "larsenc":  ("Larsen C", "Peninsula, cold-water", -66.70, -64.20),
    "ross":     ("Ross (Byrd Glacier)", "Ross, cold", -80.40, 159.50),
    "ronne":    ("Ronne (Rutford Ice Stream)", "Weddell, cold", -78.20, -83.60),
}
HALF = 150e3

if __name__ == "__main__":
    d = netCDF4.Dataset(sys.argv[1]); X = d["x"][:].astype(float); Y = d["y"][:].astype(float)
    tr = Transformer.from_crs("EPSG:4326", "EPSG:3031", always_xy=True)
    out = {}
    for k, (name, sector, lat, lon) in OUTLETS.items():
        x0, y0 = tr.transform(lon, lat)
        ix = np.where(np.abs(X - x0) <= HALF)[0]; iy = np.where(np.abs(Y - y0) <= HALF)[0]
        sl = (slice(iy.min(), iy.max() + 1), slice(ix.min(), ix.max() + 1))
        surf = np.asarray(d["surface"][sl], float); thk = np.asarray(d["thickness"][sl], float)
        out[f"{k}__x"] = X[ix]; out[f"{k}__y"] = Y[iy]
        out[f"{k}__base"] = (surf - thk).astype("f4"); out[f"{k}__thickness"] = thk.astype("f4")
        out[f"{k}__mask"] = np.asarray(d["mask"][sl], "i1")
        out[f"{k}__guess"] = np.array([x0, y0])
        print(k, name, "window", len(ix), "x", len(iy), "floating fraction %.2f" % (out[f"{k}__mask"] == 3).mean(), flush=True)
    np.savez_compressed("obs/shelves_bedmachine_v3.npz", **out)
