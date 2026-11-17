# Exhaust lit sweep via Undermind (2026-11-16)

Workspace: https://app.undermind.ai/projects/e556cfe0-55cc-4340-b9f5-c6d6182b6701 ("ARC exhaust + CFS blanket").
Five deep searches (~200 ranked papers each; summaries are from abstracts, NOT full texts):
front stability / XPT; impurity enrichment; reduced models + surrogates + validation data; neutral pressure +
pumping + molecules; power spreading S / lambda_q / QCE / ELM buffering. A sixth (FLiBe blanket validation) was
blocked by the free-tier limit (reset 16:00 UTC) and has not run.

Already in our log before this sweep: Eich 2026 (ARC), Cowley 2022, Verhaegh 2023/2025, Lipschultz 2016,
Wigram 2019, Ballinger 2021, Pshenov 2017, Kallenbach 2024 (AUG N-seeded), Henderson 2021/23, Eich 2013/2020.

## New and directly actionable (ranked by how much they touch an open item)

| Open item (ours / CFS-named) | Paper | Why it matters |
|---|---|---|
| ARC XPT front between X-points | Umansky 2017 NME, doi:10.1016/J.NME.2017.03.015; Umansky 2019 NF, doi:10.1088/1741-4326/ab46f4 | UEDGE on X-point-target / long-leg: "passively stable fully detached" regimes; mechanism = leg power vs wall losses + neutral confinement + secondary X-point. Closest prior art to our ARC question. |
| same | Lee et al. 2025 PRL 134 185102, doi:10.1103/physrevlett.134.185102 | "X-point target radiator regime": reduced front-position sensitivity near the secondary X-point. |
| same, experiment | Lonigro et al. 2026 NF, doi:10.1088/1741-4326/ae948e (PDF open) | FIRST experimental XPT discharges (MAST-U). Possible validation row. |
| DLS vs our fronts | Kryjak et al. 2026 NF "DLS-Extended", doi:10.1088/1741-4326/aea0ec (PDF open) | DLS with impurity radiation location (STEP). Direct upgrade of the Cowley/DLS comparison we ran on V3A. |
| Ar enrichment (need 6, regression ~1) | Kallenbach 2024 NF, doi:10.1088/1741-4326/ad3139 | AUG enrichment by species He/N/Ne/Ar/Kr; Ar > 3x Ne. |
| same, reduced model | Stangeby & Moulton 2020 NF, doi:10.1088/1741-4326/ab9e16 | Simple analytic leakage model (stagnation-point crossing before ionisation). Implementable in Leg1D/Sol2D as an enrichment estimate. |
| same | Senichenkov 2019 PPCF (doi:10.1088/1361-6587/ab04d0); Senichenkov 2025 NF (doi:10.1088/1741-4326/adcad0, PDF open); Newton 2025 NF STEP enrichment (doi:10.1088/1741-4326/adf7bb, PDF open) | Leakage mechanisms; SOLPS retention comparison across seed gases; reactor-geometry enrichment. |
| pump/throughput ceiling (audit pt 4) | Park et al. 2024 NF, doi:10.1088/1741-4326/ad4f9d (PDF open) | Time-dependent SOLPS of SPARC: pumping/puff actuator design. Nearest CFS-device pumping numbers. |
| same | Lore et al. 2024 NF SPARC H-mode SOLPS, doi:10.1088/1741-4326/ad85f3 (PDF open) | SPARC divertor reference solutions. |
| molecules / MAR (open: no molecules in exchange mode) | Verhaegh 2023 (Ver23c, molecular CX rate, PDF open); Bryant 2025 NF Yacora rates, doi:10.1088/1741-4326/adb3bb; Myatra 2023 ion-molecule elastic, doi:10.1088/1741-4326/acd9da; Osborne 2024, doi:10.1088/1741-4326/ae09b9 | D2+ x100 and ion sinks x2 from the CX rate alone; MAST-U molecular power loss ~10% P_SOL. Quantifies what we're missing. |
| reduced-model benchmark peers | DIV1D series: Derks 2024 PPCF (doi:10.1088/1361-6587/ad2e37), Kobussen 2025 NF (doi:10.1088/1741-4326/aded23), Lee 2026 PPCF (doi:10.1088/1361-6587/aeac11) | Closest analogue to Leg1D: ~50% agreement with mapped SOLPS on TCV/MAST-U/AUG. A fair bar to compare ourselves against. |
| fluid vs kinetic neutrals | Horsten 2022 NME, doi:10.1016/j.nme.2022.101247 | JET-ILW: kinetic/fluid/hybrid neutrals vs experiment. Sets expectations for our diffusive neutrals. |
| validation data | Moscheni 2025 NF, doi:10.1088/1741-4326/ae287c (PDF open) | Open 32-machine database of puff rates for detachment access. Cheap new validation row. |
| same | van Berkel 2025 NF, doi:10.1088/1741-4326/ae30f1 (PDF open) | Six-device time-dependent exhaust response database (dynamic validation). |
| surrogates (for bake / browser) | Poels 2023 NF, doi:10.1088/1741-4326/acf70d; Zhu 2025 PoP DivControlNN, doi:10.1063/5.0267930 | Neural 1-D divertor surrogate; DivControlNN is the one surrogate validated in real control (KSTAR). |
| S has no scaling (CFS assume 4) | Scarabosio 2015 JNM, doi:10.1016/J.JNUCMAT.2014.11.076; Sieglin 2016 | S vs open/closed divertor (JET, AUG); S depends strongly on target T and density. |
| ELM buffering by detachment | Flanagan 2025 NF, doi:10.1088/1741-4326/ae11c5 | MAST-U Super-X: buffer holds if P_gas [Pa] >~ 0.67 dW_ELM [kJ]. Testable for ARC directly. |
| n_sep / alpha_t / QCE | Silvagni 2026 NF (doi:10.1088/1741-4326/aeac6b); Lomanowski 2026 arXiv 2607.18558 (SPARC separatrix op space under exhaust constraints) | Multi-machine n_sep regression; SPARC exhaust-constrained op space (CFS-adjacent, very recent). |

## Takeaways from the summaries (abstract-level, verify before quoting)
- No paper establishes a seeding-driven detachment cliff at fixed density in a long leg; DIII-D bifurcations are
  drift-driven (Jaervinen 2018/2020). Consistent with our retraction of the "cliff".
- Neutral pressure is not a universal proxy for target flux (C-Mod: pressure stays high after Γ_t drops 10x);
  calibrate per geometry. Supports our flux-inferred p_div comparison convention.
- Enrichment is condition-dependent (DIII-D induced flow gave Ar up to 17), so "~1 from regression vs 6 needed"
  is a spread, not a hard limit.

## PDFs fetched directly (no Undermind), 2026-11-16
OA links from the OpenAlex API, then arXiv / OSTI / university repositories before IOP; each file was checked for a %PDF header.
23 of 28 are in exhaust/refs/lit/<citekey>.pdf (gitignored).
Got: Uma17 Uma19 Lon26 Kry26 Kal24 Par24b Lor24 Sen25 New25 Mos25 Ber25c Der24 Kob25 Hor22b Bry25 Mya23b Osb24
Fla25 Sil26 Poe23 Zhu25 Wig19 Kua17 (arXiv 1809.10555).
Missing: Sta20 Stangeby-Moulton (IOP blocks scripted fetch; OSTI 1651225 has no file), Lee25 PRL (no OA copy found),
Lee26 PPCF (IOP blocked), Sen19 PPCF (closed), Sca15 JNM (closed). Get these via browser/library or Undermind upload.

## Round 2 (Undermind upgraded, 2026-11-16 afternoon)
Four more deep searches: Lengyel/2PM threshold validation; non-coronal Ar + impurity transport; W erosion limits;
FLiBe blanket validation. Full-text reads (Undermind read_pdfs, or pdftotext on our local copy for Uma19), recorded
below. Numbers are as reported by the readers; check against the PDF before quoting them publicly.

### Front stability / XPT
- **Umansky 2019 (UEDGE, ADX):** front position is set by energetics. Radial power to the baffle sidewall between
  the throat and the front gives negative feedback. P_max (detached) ∝ L_leg (linear). Needs a baffle close to the
  separatrix; 100% recycling and albedo (no pumping). With albedo < 1 or R < 1, detachment "can be lost".
  The XPTD holds the front near the secondary X-point at higher P than the SXD. The power at which the front reaches
  the primary X-point is about the same in every geometry. Radial transport is a diffusive assumption ("entirely an
  open question").
  -> TEST FOR US: decompose our ARC tube energy sinks into sidewall vs volumetric, and check P_max ∝ L_leg.
- **Wigram 2019 (UEDGE, ARC):** diffusive neutrals, NO pumping, 100% recycling, no first wall.
  - SXD at 0.5% Ne (fixed fraction): detached 80-108 MW, with a big hysteresis loop. It reattaches above 108 MW and
    does not re-detach until below 62 MW.
  - Unseeded XPTD: hysteresis only 2-4 MW; detaches at 105 MW with n_sep 1.5e20.
  - No front-position numbers; does NOT show the front held between the X-points.
- **Lonigro 2026 (MAST-U XPT, first experiments):** the front was only seen UPSTREAM of the secondary X-point, about
  0.4 m poloidal from the target. Divertor radiation is 150-200% of SXD. No tables or data release; plots only.
  "No experimental validation of a reduced model for XPT yet" — an opening for us.
- **Kryjak 2026 DLS-Extended:**
  - Model: d(q/B)/ds = f n_u²T_u²/T² L(T) − Q_in, with constant electron pressure and no neutrals. The front is a
    virtual target (0.5 eV, 5% q).
  - Broad Ar radiation drives f_R,eff toward 1. For f_R = 2: non-coronal Ar gives 1.44 outer, Ne 1.25, SOLPS-Ar
    1.38. So K_fR is about halved and K_L about doubled.
  - Window W = C_X/C_t. Matches SOLPS cumulative radiation profiles to ±1-2 pp with the SOLPS cooling curve, but
    ±14 pp with ADAS.
  -> Our V3A DLS check used the thin-front DLS. Rerun it with B_eff weighting (Eq. 14/17); ARC's f_R benefit is
    likely overstated.

### Pumping / particles
- **Park 2024 (SPARC time-dependent SOLPS):**
  - Pumping: V2a pump albedo 0.95, about 12 m³/s effective.
  - Fuelling: OMP D2 puff 5e21 at/s baseline, scanned 1e21-2e22.
  - Neutral pressure: near-strike 15-18 Pa; pump chamber 1.15-1.6 Pa (V2a), 0.1-0.3 Pa (V2e).
  - Response times: neutrals about 50 ms, n_sep 100-200 ms.
  - Outer-target heat flux is still 50-60 MW/m² with D only.
  Compare our ARC floor-pump ceiling: 2.3e21/s at a 0.05 Pa pump face. SPARC's pump-side pressure is 20-30x higher.
  This supports moving the pump to the PFR / strike-point side.

### Enrichment
- **Senichenkov 2025 (SOLPS, AUG geometry), η_ID,ped at f_rad 0.5 / 0.7:**

  | species | η at 0.5 | η at 0.7 |
  |---|---|---|
  | N | 1.09 | 1.51 |
  | Ne | 0.50 | 0.86 |
  | Ar | 1.43 | 2.24 |
  | Kr | 2.28 | 3.96 |

  - Ar is likely underestimated: no CR rates were used.
  - The "experimental" η from puff ratios is 3-10x lower than the volume η. The definition matters for CFS's "1 vs 6".
  - Retention is set by l_ion ~ v_n/(n_e<σv>) relative to the distance to the impurity-flow stagnation point.
- **Newton 2025 (STEP, SOLPS+EIRENE, no drifts):**
  - Outer-leg Ar enrichment 0.5-15, rising with seeding. Inner leg 0.1-0.2 unless seeded directly.
  - Pump pressure about 6 Pa; 261.5 m³/s per duct.
  - Friction pushes Ar+ upstream from its ionisation point.

### Threshold models
- **Moulton 2021:** basic Lengyel over-predicts c_Ne by 4.3x vs SOLPS-ITER (ITER). Scalings (c vs n_u, q vs n_u)
  agree after rescaling.
  - Pieces: t_other (neutrals, radial transport, convection) about 2x; T_i/T_e (constant electron pressure) 1.5x.
  - Warns that the B-variation term t_B (1.1x on ITER) needs proper treatment for Super-X-like legs. That applies to
    ARC.
- **Body 2025 (CFS's extended Lengyel):**
  - b = 3 broadening (S = 1.22 λq) takes the 4.9x over-prediction to slope 0.98.
  - Convective-loss fits f = 1 − A[1 − exp(−T_t/w)]^s, calibrated at q⊥,t = 1 MW/m². Recalibrate outside
    0.1-10 MW/m².
  - No ARC, long-leg or argon validation. One AUG Ne+Ar point agrees within 2x.
- **Roeltgen 2025:** 1-D SOL with τ = (τ∥⁻¹ + τ⊥⁻¹ + τ_max⁻¹)⁻¹, τ⊥ = (s sinα)²/D⊥, and L_z(T, τ, n_H/n_e).
  Non-coronal radiation can be orders of magnitude above coronal. No per-species factor table.
  -> A candidate upgrade for Leg1D's coronal Ar.

### Validation data
- **Moscheni 2025:** 457 detachment-onset entries from 32 devices (264 experimental), including SPARC/ARC-class
  sims.
  - Data: Zenodo 10.5281/zenodo.15878965 (download blocked today by a Zenodo rate limit; retry).
  - Protocol: hold out the DOD = 1 cases; report fractions within 1.5x / 3x / 6x. Their own fuel law reaches
    geometric mean factor 1.7.
- **Kobussen 2025 (DIV1D + molecules + atomic momentum, MAST-U):** benchmarked against SOLPS only, with no
  experiment. Molecules are the main reason rollover moved to the right density. Diverges above n_X 7e18.

### Blanket (CFS)
- **Delaporte-Mathurin 2025 "BABY 1L":** ClLiF salt (LiCl-LiF), NOT FLiBe; a different campaign from LIBRA FLiBe-1L.
  - Runs 1-4 TBR (×1e-3): 2.39 / 2.15 / 4.03 / 2.58 measured vs 2.08 OpenMC.
  - Run 3 is high from an H2-swap release.
  - No per-run uncertainties. The aggregate OpenMC TBR is inconsistent within the paper (2.8 vs 2.08e-3).
  - OpenMC inputs and data: github.com/libra-project/baby-1l-paper (Zenodo 10.5281/zenodo.17201068).
  - A cheap extra breeding benchmark for the browser engine. Needs a ClLiF pack.
- Also fetched to Vega/blanket/refs/lit:
  - Aimetta 2023 NSE (ARC nuclear-data UQ, ~0.9% TBR; ours is 0.67%).
  - Meschini 2025 (trapping vs inventory).
  - Delaporte-Mathurin 2024 (BABY 100 mL).
  - Sarnecki 2026 (FLiBe permeation uncertainty).
  - Yang 2026 (permeability inference, arXiv 2605.12750).

### PDFs added in round 2
- exhaust/refs/lit: Roe25, Mou21, Bod25 (arXiv 2504.05486), Hen24b, Cha24.
- Vega/blanket/refs/lit: Del25, Del24, Aim23, Mes25, Sar26, Yan26c.
- Not fetchable: Cor24, Kir23 (W erosion; IOP blocks scripts).
