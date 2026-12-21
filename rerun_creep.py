"""Creep-closure reruns after the restoring-density fix (shelfmelt.Creep now uses rho_w - rho_i).

Reruns every job in experiments.JOBS with group "creep closure" (shear, sin^2/3, plume, and DNS law with
flat stratification; eta = 1e14, 1e15, 1e16 Pa s, plus 5e13 Pa s; 40 x 4 km, 20 m grid), seeds 1 and 2, and writes
results/<name>.npz with runner.work, so the figure code (figures.py: figS_oat, figS_profiles) picks them up.
Old creep files in results/ and mac/results/ are moved to results_creep_rhow/ first (they used rho_w).
Also runs the matching no-creep reference (creep_eta = 0) for each variant and seed, as group "creep off".

Usage: python3 rerun_creep.py NPROC        (24 creep runs + 8 references, about 3 min each on one core)
"""
import os, sys, shutil
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import experiments as ex, runner, shelfmelt as sm

assert "rho_w\"] - p[\"rho_i" in open(sm.__file__).read(), "shelfmelt.py does not have the density fix"


def jobs():
    J, seen = [], set()
    for j in ex.JOBS:
        if j["group"] != "creep closure" or j["name"] in seen: continue
        seen.add(j["name"])
        for s in (1, 2):
            p = dict(j["params"], seed=s)
            J.append(dict(j, params=p, seed=s, name=j["name"].replace("__s1", f"__s{s}")))
    for v in sorted({j["variant"] for j in J}):
        for s in (1, 2):
            j0 = next(j for j in J if j["variant"] == v and j["seed"] == s)
            p = dict(j0["params"], creep_eta=0.0)
            J.append(dict(j0, params=p, group="creep off", label="0", name=f"creepoff__0__{v}__s{s}"))
            # lower end of inverted Filchner-Ronne viscosities (Humbert et al. 2022): 5e13 Pa s
            p = dict(j0["params"], creep_eta=5e13)
            J.append(dict(j0, params=p, label="5e+13", name=f"creepclosure__5e+13__{v}__s{s}"))
    return J


def move_old(J):
    os.makedirs("results_creep_rhow", exist_ok=True)
    for j in J:
        for d in ("results", os.path.join("mac", "results")):
            f = os.path.join(d, j["name"] + ".npz")
            if os.path.exists(f):
                shutil.move(f, os.path.join("results_creep_rhow", d.replace(os.sep, "_") + "__" + j["name"] + ".npz"))


if __name__ == "__main__":
    J = jobs()
    if "--keep" not in sys.argv: move_old([j for j in J if j["group"] == "creep closure"])
    os.makedirs(runner.RES, exist_ok=True)
    todo = [j for j in J if not os.path.exists(runner.path(j))]
    print(len(todo), "jobs", flush=True)
    with Pool(int(sys.argv[1]), maxtasksperchild=1) as P:
        for i, (name, dt, st) in enumerate(P.imap_unordered(runner.work, todo), 1):
            print(f"[{i}/{len(todo)}] {name} {dt/60:.1f} min {st}", flush=True)
