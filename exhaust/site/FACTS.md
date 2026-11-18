# iph.so/exhaust: fact sheet (single source for every number on the site)

As of the baseline exhaust-baseline-2026-11-17 (StoneLab 648da6f, scorecard datasets in
stonelab-runs/exhaust-scorecard/sc1116/datasets_baseline). Every page must quote these numbers and nothing else.

## The model
- Plasma: 1-D fluid along each SOL flux tube (Leg1D): density, parallel momentum, electron and ion energy (two-temperature default), kinetic sheath at the target, recycling, hydrogen and impurity radiation (ADAS/RADAS rates), adaptive grid.
- Neutrals: 2-D diffusive neutral gas on the poloidal plane inside the wall, coupled to the tubes (Sol2D). D2 molecules (AMJUEL reduced set) exist but coupled runs do not converge yet.
- Inputs: equilibrium (CFS V3A gEQDSK), wall outline (CFS published 33-point contour, "not final"), P_sep, n_sep, lambda_q, impurity fraction (fixed fraction of n_e), cross-field D and chi (prescribed).
- Not modelled: core, turbulence (cross-field transport is prescribed), drifts, ELMs/transients, kinetic (Monte Carlo) neutrals, erosion, 3-D effects, impurity transport (argon is a fixed fraction).

## Validation (two-temperature default unless stated)
- AUG #39520 nitrogen to detach, at n_u 3.3e19: ours 2.47 %, measured 2.0 +/- 0.5 %, extended Lengyel (Body 2025) 3.8 %, ours single-T 4.08 %. Ours reproduces the measured density scaling.
- TCV-X21 outer-target profiles, mean Ricci distance over 8 observables (lower is better): ours 2.32, two-point model 2.25, GRILLIX 2.97, GBS 6.01 (TOKAM3X 4.18 over 4). Ours single-T 2.00. Target T_e runs 1.3-1.5x high.
- MAST-U front vs density: conventional divertor matches (one calibration point); Super-X and elongated fronts move ~3x too easily. Main miss; points at missing baffle/sidewall neutral physics.
- Hermes-3, argon front on a 30 m tube: mean front error 0.42 m (max 0.97 m); 132 s for 350 points vs 418,000 s (116 h) for Hermes-3's 13 cases (upper bound, run concurrently). 2-D slab, 20 tubes: 73 s vs 8,510 s; upstream n, T within a few %.
- Physics checks: target T grid-converged (50-1600 cells), conduction scaling within a few %, high-recycling rise then flux rollover.

## ARC (V3A), converged coupled run 2026-11-17 (viz_S30): single-temperature, atoms only
- P_sep 120 MW (60 MW to the simulated lower outer divertor; upper mirrored), n_sep 1.0e20, c_Ar 0.8 %, pump 30 m^3/s.
- 12 tubes 0.1-5.5 mm outside the separatrix: 3 nearest reach the target at 190/178/132 eV, the 4th at 11 eV, the rest detach below 1 eV; cold fronts up to 45 m from the target along B.
- Flux-inferred divertor pressure (CFS/Kallenbach definition, 2.5 deg, 900 K): 33.8 Pa vs CFS's 21 Pa.
- Pumped: 4.2e18 D/s vs ~1e23 D/s needed (CFS: ~20 Pa x 30 m^3/s). Chamber gas ~1e17 m^-3. The model fails the Kallenbach flux-to-pressure link by orders of magnitude: the main open problem.
- Argon scans predate the 15 Nov audit: no detachment thresholds quoted.

## Extended Lengyel vs ours (how to describe it)
- Lengyel: 0-D, gives the impurity fraction for detachment onset from P_sep, lambda_q, n_sep; losses from SOLPS-fitted factors; p_div from the Kallenbach relation (assumed); instant.
- Ours: resolves profiles, front position, target conditions, geometry; computes the losses; tries to compute the gas (fails today); minutes per case.

## Measurement noise (how to describe it)
- AUG threshold +/-0.5 on 2.0 (+/-25 %). TCV-X21 distance is already normalised by the experimental uncertainties; 2.00 / 2.25 / 2.32 are a tie. Only large systematic misses count (Super-X 3x, target T_e 1.3-1.5x, ARC gas).

## Proposal
- Public SPARC inputs: github.com/cfs-energy/SPARCPublic (PRD double-null and LSN freegs equilibria, L-mode LSN geqdsks, EQlibrary, IMAS device description with an approximate wall/limiter contour that CFS says is not an accurate SPARC geometry). Not yet run.
- Next validation target SPARC, against CFS's SOLPS runs (Park 2024, Lore 2024 published SPARC SOLPS; Ballinger 2021 UEDGE). Then back to ARC.
