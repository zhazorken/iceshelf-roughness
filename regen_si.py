"""Regenerate every Supplementary figure from the current-code runs (Dec 2026).
results_ed/ (rerun_ed.py, rerun_vuln.py, rerun_ed2.py, rerun_figs.py) takes precedence; results/ supplies the
Fig. 1 showcase runs (fig1_runs.py) and the corrected creep runs. 1D figures read oned/*.pkl.
Usage: python3 regen_si.py [name ...]   (no names: all)"""
import sys, subprocess
import matplotlib.figure as mf
mf.Figure.suptitle = lambda self, *a, **k: None          # titles go in the captions
import figures as F, main_figs as MF

R = F.load(["results_ed", "results"])                     # first directory wins on duplicate names
JOBS = {
    "S1": lambda: F.figS_resolution(R), "S3": lambda: F.figS_ens(R), "S7": lambda: F.figS_strat(R),
    "S8": lambda: F.figS_snaps(R), "S9": lambda: F.figS_terrace(R), "S11_12": lambda: F.figS_v3(R),
    "S13": lambda: F.figS_stair(R),
    "S5": lambda: F.figS_profiles(R, "creep closure", "FigS5_creep", ""),
    "S6": lambda: F.figS_profiles(R, "ice speed", "FigS6_icespeed", ""),
}
SCRIPTS = {"S14": ["figs_extra.py", "figS_tz"], "S16": ["figs_stair.py"], "S17": ["figs_mo.py"], "S18": ["figs_scales.py"]}
want = sys.argv[1:] or list(JOBS) + list(SCRIPTS)
for k in want:
    if k in JOBS:
        try: JOBS[k]()
        except Exception as e:
            import traceback; print("FAILED", k, repr(e)); traceback.print_exc()
    elif k in SCRIPTS:
        r = subprocess.run([sys.executable] + SCRIPTS[k], capture_output=True, text=True)
        print(k, "ok" if r.returncode == 0 else "FAILED " + r.stderr[-600:])
