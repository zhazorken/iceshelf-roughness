"""2-20 km rms with the shelf-mean draft removed before the spectrum (Dec 20, 2026), for Fig. 5b,c consistency.
Observed: each transect minus the median of the nine transects; model: each line minus the run's mean draft zbar.
Then obs_compare.psd_lines / band_rms as before (quadratic detrend, Hann window, 2-20 km band, median over lines).
Prints the old (absolute-depth) and new values for the five shelves and the build-up steps.
Usage: python3 rms_draft_removed.py"""
import glob, pickle, numpy as np
import obs_compare as OC, obs_shelves as OS
from main_figs import BUILD

def obs(k, remove=True):
    s, Z, _ = OS.transects(k); keep = (s > 0.5e3) & (s < 39.5e3); Z = Z[:, keep]; Z = Z[np.isfinite(Z).mean(1) > 0.75]
    if remove: Z = Z - np.nanmedian(Z, 0)[None, :]
    kk, P = OC.psd_lines(Z); return OC.band_rms(kk, P)

def model(f, remove=True):
    r = pickle.load(open(f, "rb")); r["params"]["dx"] = float(r["params"]["dx"])
    xs, Z = OC.model_lines(r)
    if remove: Z = Z - np.interp(xs, r["x"], r["zbar"])[None, :]
    kk, P = OC.psd_lines(Z); return float(np.median(OC.band_rms(kk, P)))

if __name__ == "__main__":
    for k in ("dotson", "larsenc", "ronne", "pig", "totten", "thwaites", "ross"):
        print(f"{k:9s} old {np.median(obs(k, False)):5.1f}  new {np.median(obs(k)):5.1f}")
    for k_, lab, _ in BUILD:
        fs = sorted(glob.glob(f"results_coarse/build_{k_}.pkl") + glob.glob(f"results_coarse/build_{k_}s[23].pkl"))
        o = [model(f, False) for f in fs]; n = [model(f) for f in fs]
        print(f"{lab:36s} old {np.mean(o):5.1f} ({min(o):.0f}-{max(o):.0f})  new {np.mean(n):5.1f} ({min(n):.0f}-{max(n):.0f})")
