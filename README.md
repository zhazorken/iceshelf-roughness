# How does the ocean roughen ice shelves? Model and figure code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25467828.svg)](https://doi.org/10.5281/zenodo.25467828)

Kinematic model of an advecting ice-shelf base reshaped by slope-dependent melt, and the scripts that make every
figure, Extended Data item and Supplementary Video 1 of Zhao, "How does the ocean roughen ice shelves?"
(submitted to Nature Geoscience). Code archive (all versions): https://doi.org/10.5281/zenodo.25467827. Model output: https://doi.org/10.5281/zenodo.25468430. Licence: MIT (`LICENSE`).

## Requirements
Python 3.10 or newer; `pip install -r requirements.txt`. The video needs ffmpeg (or `imageio-ffmpeg`).

## Main pieces
- `shelfmelt.py`: the model (geometry, melt laws incl. the DNS convective-shear law, stratification closures, Monin-Obukhov closure, pooling, aging ponds, seeding, diagnostics).
- `experiments.py`: all experiment definitions (job list); `runner.py`, `rerun*.py`: run jobs in parallel.
- `terr2d_z.py`, `terr2d_wide.py`: plan-view terrace experiments; `oned/`: along-flow (1D) terrace model and regime maps.
- `mix_scan.py`, `prod_scan.py`, `buildup.py`, `robust_runs.py`, `movie_runs.py`: pond, build-up, robustness and movie runs.
- `obs_transects.py`, `obs_compare.py`, `aniso_obs.py`: BedMachine transects, spectra and anisotropy (needs `obs/amundsen_bedmachine_v3.npz`, cut from BedMachineAntarctica-v3.nc with `extract_amundsen.py`; the seven-shelf extract `obs/shelves_bedmachine_v3.npz` with `extract_shelves.py`).
- Figures: see the script map below.

## Reproducing
Either download the model output from Zenodo into `results*/` (fastest), or rerun it:
1. BedMachine Antarctica v3 (NSIDC-0756): with `BedMachineAntarctica-v3.nc` in this folder, run
   `python3 extract_amundsen.py` and `python3 extract_shelves.py BedMachineAntarctica-v3.nc`, then move the two
   `.npz` files into `obs/`.
2. Runs (NPROC = number of cores): `rerun_vuln.py`, `rerun_ed.py`, `rerun_ed2.py`, `rerun_figs.py`, `rerun_smooth5.py`,
   `rerun_creep.py`, `fig1_runs.py`, `buildup.py`, `shelf_runs.py`, `threshold_scans.py`, `movie_runs.py CASE`, and the
   along-flow terrace sweeps in `oned/` (`regime_z.py`, `scales_z.py`, `sweep2.py`, `sweep3.py`). A few hours on a
   10-core laptop.
3. Derived results: `python3 vuln.py; python3 surface_frac.py`.
4. Figures: the scripts in the table below (main_figs.py: `python3 -c "import figures as F, main_figs as M; M.fig2(F.load(['results']))"`),
   then `python3 regen_si.py` and `python3 figs_ponds.py` for the Supplementary figures.

BedMachine Antarctica v3: NSIDC-0756 (Morlighem et al., 2020).

## Figures: script map (Nature Geoscience v18, December 20, 2026)
Run each script from this folder; PDFs go to `figs/` and are copied to `../figures_v18/`.

| Item | File | Script | Data |
|---|---|---|---|
| Fig. 1 | Fig2_morphology | `main_figs.fig2` -> `fig1_compact.py` (`WITH_3D = False`) | `results/` showcase, `results_coarse/` (`fig1_runs.py`) |
| Fig. 2 | Fig2_3d | `fig2_3d.py` | as Fig. 1 |
| Fig. 3 | Fig3_contrast | `fig2_hero.py` (+ `fig2_hero_b.py`) | `results_ed/` |
| Fig. 4 | Fig5_terraces | `fig3_terraces_v2.py` (+ `fig3_parts.py`) | `results_coarse/`, `oned/` |
| Fig. 5 | Fig_pineisland | `fig4_shelves.py` (+ `_b`, `_c`) | `results_coarse/build_*` (`buildup.py`), BedMachine transects |
| Fig. 6 | Fig_vulnerability | `fig_vuln_v2.py` (+ `_c`) | `vuln.py`, `surface_frac.py` (from `results_ed/`) |
| ED Fig. 1 | Fig1_setup | `figures.fig1` | model setup |
| ED Fig. 2 | FigED_incisions | `main_figs.py` | `results_ed/` |
| ED Fig. 3 | FigED_lines | `ed_lines.py` (+ `ed_lines_spec.py`, `ed_lines_height.py`) | as Figs 3, 5, 6 |
| ED Fig. 4 | FigS10_agingponds | `figs_ponds.py` | `results_ed/` |
| ED Fig. 5 | Fig6_spectra | `fig_spectra.py` | `results_ed/`, BedMachine |
| ED Fig. 6 | FigS4_channels | `figures.figS_channels` | `results_ed/` |
| ED Fig. 7 | FigS15_surface_fracture | `figs_extra.py` | `results_surface_frac.pkl` |
| ED Fig. 8 | FigED_shelves | `shelf_summary.py` | `results_shelves/` (`shelf_runs.py`) |
| ED Fig. 9 | FigS2_oat | `figures.figS_oat` via `regen_si.py` | `results_ed/` |
| Supplementary | FigS* | `regen_si.py` (all, or keys S1 ... S18), then `figs_ponds.py` | `results_ed/`, `results_coarse/` |
| Supp. Video 1 | MovieS1.mp4, MovieS1_lastframe.png | `movie_runs.py CASE` (shear, conv, terr, saw, smo), then `make_movieS1.py` | `results_coarse/movie_*.pkl`, `mix_convA03show.pkl` |

Notes
- Style: `figures.py` sets Arial with STIX Sans maths, one palette (`COL`, Okabe-Ito) and one set of names
  (`NAME`/`SHORT`); `figures.save()` keeps printed text at 5 to 7 pt. `python3 tools/font_audit.py figs/*.pdf` checks it.
- Relief at 2 to 20 km (Fig. 5, ED Figs 3b and 8) is measured about the shelf-mean draft
  (`obs_compare.remove_mean_obs` / `remove_mean_model`); `rms_draft_removed.py` prints old and new values.
- `make_movieS1.py` uses ffmpeg from the `imageio-ffmpeg` package if ffmpeg is not on the PATH.

## Notes on the model (v1.0, December 2026)
- Viscous creep closure (`shelfmelt.py`, class `Creep`, `creep_eta > 0`) uses the ice-ocean density contrast
  `rho_w - rho_i` as restoring density. Off by default.
- Vertical strain option (`strain=1`): relief decays at the vertical strain rate of a steady shelf. Off by default.
- Inherited-relief option (`inh_amp > 0`): a 2 to 20 km random field entering at the grounding line. Off by default;
  not used in the paper.
- All runs in the paper were made with this version of the code.
