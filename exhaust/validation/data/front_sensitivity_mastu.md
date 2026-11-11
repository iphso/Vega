# Detachment front position / sensitivity vs divertor shape: validation data

Data file: `front_sensitivity_mastu.json`. Sources (PDFs and open data) are in `src/`. No physics was run. The figures were rendered at 200-400 dpi and digitised. Smooth curves and markers were traced from pixels; scatter was read by eye into binned envelopes. Each value records its method and reading error.

## What was found (front_vs_control point counts)
| Configuration | Points | Control | Front proxy |
|---|---|---|---|
| MAST-U SXD #46860 | 21 | f_GW 27-47 % | Ionisation front (Balmer inference), m from target |
| MAST-U ED #47079 | 19 | f_GW 25-43 % | same |
| MAST-U CD (outer) | 6 + 11 + 9 + 6 = 32 | f_GW (Verhaegh); n_e,up (Federici Fig5, Fig4 MU03, Fig4 MU01) | Ionisation front; IRVB 50%-radiation, L_hat |
| MAST-U strike-point sweep #46895 | 1 (front stays at R ≈ 0.95 m) | R_t | D2 Fulcher |
| MAST-U Super-X SOLPS (Myatra) | 43 (fuelling and N-seeding, rings 2 and 5) | injection rate | Te = 5 eV, l_pol |
| TCV small vs large R_t, 3 fuelling locations (Carpita) | 16/15/17/20/16/24 | <n_e> | CIII 50 %, fraction of leg |

Key numbers:
- **Onset.**
  - CD detaches at f_GW ≈ 40 % (about 3.3e19 m^-3).
  - ED and SXD are already detached at the lowest density reached (≈ 25 %), with the front about 0.25 m and 0.33 m from the target.
  - Federici's CD outer leg (beam-heated) leaves the target at n_e,up ≈ 0.97e19.
- **Sensitivity near f_GW ≈ 40 %** (digitised):
  - CD: 0.037 m per % f_GW (≈ 0.45 m per 1e19)
  - ED: 0.0083 m per %
  - SXD: 0.008 m per %
  - Ratio ≈ 4.5, against the paper's reported "factor 5".
- **DLS predictions.**
  - Verhaegh Table 2 onset relative to CD is −55 % (SXD) and −40 % (ED); measured is < −37 %.
  - EIR-onset comparison: model +36 % / +106 % against measured +27 % / > +52 %.
  - C_t from the open dataset: CD 0.452, ED 0.288, SXD 0.216 (a.u.), plus C_t(R_t) over the 25-point strike-point sweep.
  - Federici CD C1 profiles: outer window C1(X)/C1(t) ≈ 1.65 (stable). Inner C1 falls toward the X-point (unstable), which matches the observed inner-leg jump.
  - Myatra generalised-DLS l_pol(C_l,norm) on rings 2 and 5. In the DLS curve the front reaches the X-point at C ≈ 3.5. The SOLPS Te = 5 eV point is only at about 0.5 m when C ≈ 3.
- **SOLPS.**
  - Myatra Figs 3 and 8 are digitised.
  - In Verhaegh, the ED and SXD SOLPS fronts sit at R ≈ 0.95 m and the CD SOLPS case is attached.

## Geometry available for a 1-D model
- Per MAST-U shape (Verhaegh Table 1): R_t, F_x, F_R = B_x/B_t, L_par (midplane to target), L_pol (X-point to target).
- TCV (Carpita Table 1): 1/B_tot at the strike point, L_par, f_x.
- One |B|(l) profile: Myatra ring 2 (an early Super-X design equilibrium), 24 points. It gives B_x 1.17 T, B_t 0.44 T, l_X 14.4 m and L 23 m.
- Federici C1(L_hat) profiles for a CD equilibrium.

## Missing pieces (biggest gaps)
1. **No |B|(s) or L_par(X-point to target) for the actual 46860, 47079 and 46866 equilibria.** Absolute B_x and B_t are not given either, only their ratio F_R.
   - This needs EFIT equilibria, which are not public in these sources.
   - Possible proxies: B_phi ≈ B0·R0/R using B_t = 0.8 T (Verhaegh; the paper states MAST-U minor radius 0.6 m, so R0 ≈ 0.9 m is the major radius it implies), or the Myatra profile.
2. **Ip, q95 and n_e,sep are not stated in Verhaegh 2024.**
   - P_SOL per shot is in the dataset: about 1.1-1.2 MW.
   - The n_e,sep quoted for #46895 ("0.8e18") looks like a typo for 0.8e19.
   - The control variable there is core f_GW, not upstream density.
3. **No impurity-seeding experiments.** MAST-U data is fuelling and density only. The seeding scan exists only in SOLPS (Myatra, nitrogen).
4. **Federici CD data is scatter.** I stored binned envelopes with ±0.1-0.2 L_hat spread, not per-point values.
5. **The Carpita TCV markers overlap,** so a subset is missed or merged.
6. **Optional sources not fetched:** Lipschultz 2016, Cowley 2022, Theiler/Harrison 2017. The DLS formula and B_x/B_t dependence are recorded from Myatra and Verhaegh instead. The Myatra NF 2023 full text was blocked; the PR24206 preprint of the same study was used.

## Caveats
- **Different front proxies:** ionisation source, total radiation, Te = 5 eV and CIII. They are not interchangeable. CD radiation fronts move off the target well before the ion-flux roll-over.
- **Different equilibria:** the Verhaegh dataset's CD spectroscopy file is shot 46762, but Table 1 lists 46866. The Myatra SOLPS equilibrium is not an experimental shot.
- **Reconstructing MAST-U fronts from raw data:** the open dataset (doi:10.14468/9m0q-kc26, 1 GB) holds the per-line-of-sight ion-source Monte Carlo results. The fronts could be rebuilt from it if the digitised Fig. 2b is not precise enough. The zip was not kept locally.
