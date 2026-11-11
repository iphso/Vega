# Detachment onset vs nitrogen concentration: AUG and JET validation data

Data file: `detachment_onset_aug_jet.json`. Source PDFs are in `src/`. No physics was run to build it.

## What's in it
- **23 nitrogen-seeded points from Henderson et al., NME 28 (2021) 101000.** 13 are AUG and 10 are JET.
  - c_N is the outer-divertor N/D fraction measured by N II spectroscopy at partial detachment: AUG T_div = 3-5 eV; JET LP j_sat roll-over in the window t - t_seed = 1-2.5 s.
  - The paper has no data table. All values were digitised from the vector paths in Figs. 8 and 10 (marker centres to about ±0.05 %-pt), so error bars are the plotted bar ends.
  - Each point also carries the paper's Lengyel, Kallenbach, Goldston and Reinke predictions from Fig. 10a-d, both as plotted and divided back by the per-device multiplier printed in each panel.
- **1 well-characterised AUG point, #39520 at t = 5 s** (Body/Kallenbach/Eich, arXiv 2504.05486, section 7.4).
  - Measured: c_N = 2 ± 0.5 %, c_Ar = 0.1 ± 0.05 %, P_sep = 5.5 MW, n_e,u = 3.3e19, p_div = 1.9 Pa, T_e,t ~ 2 eV, I_p = 1 MA.
  - Geometry given: L_par = 20 m, L_div = 5 m.
  - Extended-Lengyel prediction: c_N = 3.8 %, c_Ar = 0.19 %.
- **Scalings with exponents and uncertainties:**
  - Henderson 2021 Eqs. 3-6. AUG: c_N ∝ P_div,outer^1.19±0.32 n_sep^-2.77±0.36. JET: c_N ∝ n_sep^-2.43±0.27.
  - The Kallenbach q_det formula, with its f_Z values from several sources.
  - The Kallenbach 2018 relation n_sep = 2.65 p0^0.31.
  - The extended-Lengyel exponents read from Body Fig. 6: n^-2.6 P^1.7 (basic Lengyel gives n^-2.0 P^1.3).
- **Published agreement levels:**
  - Lengyel over-predicts c_N: it needs ×0.18 on AUG and ×0.34 on JET (about 5.5x and 2.9x too high).
  - Kallenbach model: ×0.64 on AUG, ×1.81 on JET.
  - Body et al.'s basic Lengyel vs Kallenbach 1D model: a factor of 4.9 plus a +15 % offset.

## Per-point coverage
- **AUG:** only c_N, its error, and the fitted/model values are known per point. P_div,outer, n_sep, I_p and shot numbers are not published per point, only as ranges (n_sep 2-4e19, P_sep 3.5-12 MW, I_p 0.8/1.0/1.2 MA, q95 4-5).
- **JET:** I_p 2.5 MA, B_T 2.7 T, q95 3 and P_div,outer 6-6.5 MW are the same for all points. n_sep per point is DERIVED by inverting Eq. 6 on the digitised regression value; this is exact up to digitising error, and it lands at 2.2-3.5e19, matching the paper's Table 1.

## Biggest gaps
1. AUG per-point P_div and n_sep are missing. Without them the 13 AUG points cannot be run through a 1-D model individually, only checked against the scaling. The originals would need the authors' database or the Kallenbach 2015/2016 papers, which were blocked or paywalled here.
2. JET field-line geometry is missing. There is no published L_par (midplane to outer target) for the q95 = 3 vertical-target configuration. The only leads are Henderson 2023's "L_X/12 m ≈ 1.75" upscaling and a 48 m value from a different JET configuration (q95 = 5.7, horizontal target), kept as context only.
3. No published flux expansion, B_u/B_t or R_u/R_t for either machine. The only AUG pitch value is B_tor/B_pol = 5.15 at the midplane, which Body computed.
4. The AUG X-point-to-target length conflicts between sources: 5 m (Body, Kallenbach 2018) vs ~12 m (Henderson 2023/2024). They use different definitions, so an equilibrium is needed to settle it.
5. The JSON lists Henderson 2023/2024 for qualifier and geometry context only; their per-point data were not digitised. Henderson 2024 covers JET Ne/Ar with no N points. Henderson 2023 covers AUG mixed N+Ar / N+Ne, which was left out because N is not the only seed.

## Caveats
- c_N is a divertor-leg concentration (2-19 %), not an upstream fixed fraction. Uncertainty is 20-40 % on AUG and about 5 % plus averaging on JET. There is also a ΔL systematic of ±1.5 cm, and ELM handling can bias c_N low by up to 20 %.
- P_div,outer is defined differently by source: Henderson uses P_sep/2.37, while Body uses 2/3 P_sep. Convert before scoring.
- In every Fig. 10 panel one AUG point and one JET point sit exactly on x = y. The multipliers therefore look anchored to a single reference point rather than fitted.
- Fig. 8b plots 10 JET markers, but the text says 9 discharges.
- Body et al. cite Henderson 2021 results as "Hen+23", and call #39520 "Ne+Ar" although Henderson 2023 says it is N+Ar. Both are noted in the JSON.
- This file only uses these files from `src/`: `henderson2021_nme.pdf`, `arxiv_2504.05486.pdf`, `henderson2023_nf_ace2d6.pdf`, `henderson2024_nf_ad3970.pdf`, `k18_preprint.pdf` and `perezvonthun_fec2025_jet_shoulder.pdf`. The other files there (federici, myatra, verhaegh, carpita, `verhaegh_data/`) were written by another process at the same time and were not used.
