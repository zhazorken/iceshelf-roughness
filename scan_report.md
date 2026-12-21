# Referee scans, December 2026 (fast version)

Scripts: `threshold_scans.py` (runs), `scan_summary.py` (table, `scan_summary.txt`). Output: `results_scans/`
(176 runs). Every scan uses the 2 km wide domain (40 x 2 km, 20 m grid) and seeds 1 and 2, as in the
one-at-a-time tests. G is the seed mean; the crossing is where G = 1, interpolated in log G against C10.
Fast-version limits: two seeds; the smoothing scans use the 20 m grid on the 2 km domain, not the 5 m grid of
Text S5 (10 m smoothing is below the 20 m grid's resolved slope scale); the strain term is the linear decay
of relief at the steady-shelf vertical strain rate (new `strain` option in `shelfmelt.py`).

## Threshold crossings (offset-linear family)

| Scan | Crossing C10 | (C10 - 1) relative to baseline |
|---|---|---|
| Baseline, 2 km domain | 1.15 | 1.0 |
| No ambient temperature gradient (dT/dz = 0) | 1.09 | 0.6 |
| Vertical strain on | 1.41 | 2.8 |
| Creep, 1e15 Pa s (rho_w - rho_i) | 1.17 | 1.1 |
| Slope smoothing 10 m | 1.09 | 0.6 |
| Slope smoothing 20 m | 1.10 | 0.7 |
| Ice speed 300 m/yr | 1.08 | 0.5 |
| Ice speed 3000 m/yr | 1.44 | 2.9 |

- The 2 km baseline reproduces the paper's 1.15 to 1.18.
- dT/dz = 0 lowers the crossing to 1.09: the upward decrease of thermal driving accounts for about 40% of the
  margin, as the Methods estimate (factor 0.8 to 0.86 per transit) suggested.
- Smoothing: G does not fall with smaller smoothing here; the crossing moves down (1.09 to 1.10). On the 20 m
  grid this is not the same test as Text S5 (5 m grid), which found G falling with smaller smoothing.
- Ice speed: the crossing depends on residence time. Slow ice (more melt per transit) roughens more easily
  (1.08); fast ice (one third of the melt per transit) needs 1.44. The U = 300 m/yr scan is non-monotonic above
  C10 = 1.3 (G peaks at 2.05 then falls to 1.1): relief grows near the GL and then decays downstream, so G at
  30 to 38 km does not measure growth there. The crossing itself is bracketed cleanly (1.07: 0.91, 1.10: 1.17).
- Vertical strain moves the crossing to 1.41, close to the referee's expectation ("G = 1 would correspond
  to about G = 2 now": at strain-off, C10 = 1.41 gives G of about 2.1).

**Consequence for the title and abstract number.** Across configurations the crossing spans C10 = 1.08 to 1.44
(8 to 44% extra melt on a 10 deg face), and the most physical change (vertical strain) gives about 40%. The
"15%" headline holds only for the baseline without strain. The ordering of melt processes holds: shear melt
(C10 = 1) smooths in every scan; the named roughening processes have C10 of 2.4 to 10, above every crossing.

## Convective-shear melt, tidal u* scaled (A2)

| u* multiplier | C10 | G (two seeds) |
|---|---|---|
| 0.06 | 1.54 | 2.32 (2.16 to 2.49) |
| 0.07 | 1.33 | 1.73 (1.57 to 1.88) |
| 0.08 | 1.21 | 1.30 (1.17 to 1.42) |
| 0.09 | 1.14 | 1.04 (0.94 to 1.14) |
| 0.10 (paper) | 1.11 | 0.87 |

The u* scan crosses G = 1 at a multiplier of about 0.09, C10 = 1.13 to 1.14, inside the offset-linear
crossing (1.15). So convective-shear melt follows the same threshold.

## One-at-a-time creep row (2 km domain, rho_w - rho_i, two seeds)

| Process | No creep | 1e14 | 1e15 | 1e16 Pa s |
|---|---|---|---|---|
| Shear | 0.66 | 0.50 | 0.64 | 0.66 |
| sin^(2/3) | 1.89 | 1.35 | 1.81 | 1.88 |
| Plume | 2.53 | 1.30 | 2.37 | 2.52 |
| DNS law + flat strat. | 4.64 | 3.21 | 4.44 | 4.62 |

Same conclusion as the 40 x 4 km reruns: creep never changes the sign.
