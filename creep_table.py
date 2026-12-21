"""Table of G for the creep-closure reruns (rerun_creep.py): mean and range over seeds 1 and 2, with the
no-creep reference. Usage: python3 creep_table.py  -> prints a table and writes creep_table.txt"""
import glob, os, pickle
import numpy as np

rows = {}
for f in glob.glob(os.path.join("results", "creep*__*.npz")):
    z = np.load(f, allow_pickle=False)
    m = pickle.loads(z["meta"].tobytes())
    rows.setdefault((m["variant"], m["label"]), []).append(float(z["G"]))

NAME = {"dnsF": "DNS law + flat stratification", "shear": "Shear", "conv": "sin^(2/3) convection", "plume": "Plume"}
out = ["variant                         eta (Pa s)   G mean   (seed 1, seed 2)"]
for v in ("dnsF", "conv", "plume", "shear"):
    for lab in ("5e+13", "1e+14", "1e+15", "1e+16", "0"):
        g = rows.get((v, lab))
        if not g: continue
        out.append(f"{NAME[v]:32s} {('none' if lab == '0' else lab):9s}  {np.mean(g):6.2f}   ({', '.join(f'{x:.2f}' for x in sorted(g))})")
open("creep_table.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
