"""Fig. 4 redesign (Dec 2026): model build-up against observed ice-shelf bases (BedMachine Antarctica v3).
a: Pine Island base and transects. b: relief along flow for four observed shelves (roughest to smoothest) and four
model steps. c: rms relief at 2 to 20 km for all seven shelves (observed, black) and every model step (bars, colours as b).
Only BedMachine measurements are shown for the other shelves (same transect method as Pine Island,
obs_shelves.py); the shelf-specific model runs of Extended Data Fig. 7 are not used here.
The old c (spectra) is drawn by ed_lines_spec.py for Extended Data (ed_lines.py).
Usage: python3 fig4_shelves.py -> figs/Fig_pineisland.pdf/.png (reads results_coarse/build_*.pkl, obs/)"""
import os, pickle, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
import figures as F
from figures import save, INK, MUTED, GRID, panel_label
from main_figs import BUILD
import obs_compare as OC, obs_transects as OT, obs_shelves as OS
from extract_shelves import OUTLETS

def logbin(k, p, n=10):
    e = np.logspace(np.log10(k[0]), np.log10(k[-1]), int(np.log10(k[-1] / k[0]) * n) + 1)
    i = np.digitize(k, e); u = np.unique(i)
    return np.array([k[i == j].mean() for j in u]), np.array([p[i == j].mean() for j in u])
hpf = lambda z, ds: z - gaussian_filter1d(z, 5000.0 / ds, mode="nearest")

# ---- observations: seven shelves, same transects and method as Pine Island
OBS = {}
for k, (name, sector, *_ ) in OUTLETS.items():
    s, Z, _ = OS.transects(k); keep = (s > 0.5e3) & (s < 39.5e3); s, Z = s[keep], Z[:, keep]
    Z = Z[np.isfinite(Z).mean(1) > 0.75]; kk, P = OC.psd_lines(OC.remove_mean_obs(Z)); r = OC.band_rms(kk, P)
    OBS[k] = dict(name=name.split(" (")[0], warm="warm" in sector, s=s, Z=Z, k=kk, P=P, rms=r)
SHOW = [("pig", "#000000", "-"), ("totten", "#000000", "--"), ("dotson", "#8a8a8a", "-"), ("larsenc", "#8a8a8a", ":")]

# ---- model build-up, three seeds per step
MOD = {}
for k_, lab, c_ in BUILD:
    fs = [f for f in (f"results_coarse/build_{k_}.pkl", f"results_coarse/build_{k_}s2.pkl", f"results_coarse/build_{k_}s3.pkl") if os.path.exists(f)]
    if not fs: continue
    per, Pall = [], []
    for i_, f in enumerate(fs):
        r = pickle.load(open(f, "rb")); r["params"]["dx"] = float(r["params"]["dx"])
        xs_, Z_ = OC.model_lines(r); kk, PP = OC.psd_lines(OC.remove_mean_model(xs_, Z_, r))
        per.append(float(np.median(OC.band_rms(kk, PP)))); Pall.append(PP)
        if i_ == 0: xs, Zm = xs_, Z_
    MOD[k_] = dict(xs=xs, Z=Zm, k=kk, P=np.vstack(Pall), rms=float(np.mean(per)), lo=min(per), hi=max(per), lab=lab, c=c_)
# model steps share one colour that darkens as mechanisms are added (no colour per step)
import matplotlib as _mpl
_ramp = _mpl.colormaps["Blues"](np.linspace(0.45, 0.95, len(MOD)))
for (k_, *_), c_ in zip([b for b in BUILD if b[0] in MOD], _ramp): MOD[k_]["c"] = c_
# Dec 20: steps are cumulative. Blues for the first three, the flat-stratification step in the pink used for
# flat stratification in every other figure, and the two pond variants (each added to flat stratification) in
# the pond light blue.
_bl = _mpl.colormaps["Blues"](np.linspace(0.40, 0.85, 3))
for k_, c_ in (("b1", _bl[0]), ("b2", _bl[1]), ("b3", _bl[2]), ("b4", F.COL["dnsF"]), ("b7", F.COL["convP"]),
               ("b5", F.COL["convP"])):
    if k_ in MOD: MOD[k_]["c"] = c_
# Dec 21: one blue ramp for the four cumulative steps (darker = more mechanisms), numbered labels; the pond runs are
# two alternative variants of step 4 (not further steps), drawn as outlined bars in their own group.
# Dec 21: only the 3% pond run (b5, as in Fig. 1c and Methods f_r = 0.03) is shown; the retention sweep is in Methods.
# Dec 21 (later): b5 is b4 + ponds (buildup.py), so it is shown as cumulative step 5; no separate variants group.
STEPS = [k_ for k_ in ("b1", "b2", "b3", "b4", "b5") if k_ in MOD]
VARS = []
_bl = _mpl.colormaps["Blues"](np.linspace(0.40, 0.95, len(STEPS)))
SLAB = {"b1": "1  shear melt, 40 m crevasses", "b2": "2  + crevasses 40\u2013250 m",
        "b3": "3  + convective-shear, weak currents", "b4": "4  + flat stratification",
        "b5": "5  + ponds, 3% retained", "b7": "+ ponds, 1% retained"}
for i_, k_ in enumerate(STEPS): MOD[k_]["c"] = _bl[i_]
for k_ in VARS: MOD[k_]["c"] = _bl[-1]
for k_ in MOD: MOD[k_]["lab"] = SLAB.get(k_, MOD[k_]["lab"])
OBSCOL = {"pig": "#8c510a", "dotson": "#c99a3d"}     # observed shelves: one earth-tone family, used in b and c
PROF = ["b1", "b4"]          # model steps drawn in b and c: simplest and with flat stratification
FS = 6.5
PART = os.environ.get("PART", "main")
if PART == "main":            # Dec 20: a map, b profiles (right, full height), c rms ladder; spectra -> ED
    fig = plt.figure(figsize=(7.2, 6.0))
    exec(open("fig4_shelves_b.py").read())
