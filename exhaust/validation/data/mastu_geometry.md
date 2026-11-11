# MAST-U outer-leg magnetic geometry (SXD 46860, ED 47079, CD 46866)

Data: `mastu_geometry.json`. Script: `mastu_geometry_trace.py` (own numpy; run as `python3 mastu_geometry_trace.py <SOLPS_shape_scan.mat> x <out.json>`).

## What equilibrium data the open dataset holds (doi:10.14468/9m0q-kc26)
It is a single 1.03 GB zip with no per-file download. I listed the members and fetched them with HTTP range reads, so the zip was never stored.
- **No EFIT/gEQDSK, no psi(R,Z) grid, no field-line or connection-length files.** `DLS/DLS_data.npz` holds only scalar C_t values (plus the strike-point-scan and TCV values). It does not contain the |B|(s) inputs.
- **`SOLPS synthetic diagnostic/SOLPS_shape_scan.mat`** (37 MB, kept) holds SOLPS-ITER B2.5 grids for CD, ED and SXD:
  - cell centres and corners;
  - the B vector (B_pol, B_phi, |B|);
  - OMP, separatrix and X-cut indices.
  
  Paper Methods 4.4 says these grids were built "using corresponding experimental magnetic equilibria". The exact shot and time are not recorded. **This file is the only usable equilibrium geometry in the dataset.**
- **`Thomson/TS_{46860,47079,46762}.mat`** (kept) give EFIT psi_n at the Thomson points against time. From these, R_sep at the OMP (t ≈ 0.45 s) is 1.385, 1.382 and 1.377 m. The SOLPS grids give 1.378, 1.378 and 1.3755 m, which is consistent. There is no Thomson file for 46866.
- **Not loaded (pickled object .npy):**
  - `General/*.npy`, including the 1.3 GB `pn_info.npy`;
  - `Spectroscopy analysis/ion_source_sink_*.npy`.
  
  A static scan of their key names shows only line-of-sight R, Z and DL plus Monte Carlo results. They contain no equilibrium. The CD spectroscopy file is **shot 46762**, not 46866.

## Extracted (lower outer leg, outboard midplane → target)
The primary flux tube is B2 ring 21, which sits 0.35-0.51 mm outside the separatrix at the OMP. The paper's DLS uses 0.5 mm. The JSON also has ring 20 (first SOL ring, 0.06-0.1 mm) and a scalar scan over rings 20-27 (up to 12 mm).

| | SXD | ED | CD |
|---|---|---|---|
| dr_sep at OMP (mm) | 0.47 | 0.35 | 0.51 |
| L_par OMP→target (m) | 21.5 | 20.8 | 16.3 |
| L_par X-pt→target (m) | 11.9 | 10.9 | 7.0 |
| L_pol X-pt→target (m), Table 1 in brackets | 1.33 (1.3) | 1.09 (1.1) | 0.67 (0.64) |
| B_x / B_t (T) | 0.868 / 0.366 | 0.842 / 0.473 | 0.836 / 0.683 |
| B_x/B_t, Table 1 F_R in brackets | 2.37 (2.3) | 1.78 (1.7) | 1.23 (1.2) |
| R_t (m), Table 1 in brackets | 1.444 (1.45) | 1.115 (1.11) | 0.793 (0.79) |
| X-point (R, Z) (m) | (0.572, -1.101) | (0.592, -1.106) | (0.591, -1.105) |
| C_t from Eq. 2, ratio to CD; dataset ratio in brackets | 0.487 (0.477) | 0.642 (0.637) | 1 |

Each tube has the arrays s_par, s_pol, |B|, B_pol, B_phi, R and Z, with 130 nodes for SXD and ED and 90 for CD. They are given on the native grid at alternating cell centres and faces. The X-point node index is stored too. B_phi·R = 0.525 T·m.

## Gaps and caveats
- **Equilibrium source is not the exact shot or time.** The geometry comes from SOLPS grids built on "corresponding" experimental equilibria. It is not an EFIT reconstruction of 46860, 47079 or 46866 at a stated time. For CD, it is unknown whether 46866 or 46762 was used. Table 1 values and the dataset's own DLS C_t ratios are matched to within about 2-6 %, which suggests the grids are representative.
- **L_par (OMP→target) does not match Table 1 at 0.5 mm.** Table 1 gives 13, 17 and 19 m; this grid gives 16-21 m.
  - Near the separatrix of this nearly connected double null, L_par diverges logarithmically.
  - The Table 1 values fall about 1.5-2.5 mm out on these grids (see `ring_scan`).
  - Any 1-D model should state which flux tube it uses. The X-point→target part is much less sensitive.
- **`params.B` in the .mat is not used.** It is about 2.37 × |B| and its meaning is unknown. I used the bb vector `params.Bp` instead.
- **For true per-shot EFIT equilibria:** they are not in this dataset. They would need MAST-U data access (UDA), which I have not attempted.
