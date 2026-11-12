# MAST-U vessel wall / lower-divertor geometry (`mastu_wall.json`)

Purpose: domain for a 2-D neutral-gas diffusion model coupled to 1-D flux tubes. It is used to test whether divertor baffling explains why the MAST-U Super-X front is less sensitive to density (Verhaegh et al., arXiv 2311.08586).

## Primary source: the EIRENE mesh in Verhaegh's own SOLPS file
`src/verhaegh_geom/.../SOLPS_shape_scan.mat` is a MATLAB v5 file, read with `scipy.io.loadmat`. It holds the full EIRENE triangle mesh (`params.Eirene_tr/Eirene_tz`, about 18-21k triangles) for each of the CD, ED and SXD cases.

To get the wall:
1. Take the boundary edges of the triangle union (edges used by only one triangle).
2. Chain them into loops. This gives two loops: the outer one (793 nodes) is the vessel and neutral-domain boundary; the inner one (60 nodes) is the B2 core boundary and is dropped.
3. Remove collinear nodes. This leaves 52 vertices.

Checks on the result:
- It is up-down symmetric.
- The CD, ED and SXD walls agree to within 7.6 mm. They differ only by a mesh chamfer at the T4/T5 corner.

This is no digitisation. It is the domain EIRENE actually used in these simulations.

What the polygon captures:
- **Main chamber:** bounded by the vessel at R = 2.0 m and the centre column at R = 0.26–0.33 m.
- **Lower baffle block:** solid and gas-tight. It spans R = 0.82–2.0 m and Z = -1.007 to -1.59, from the "nose" (minimum R 0.82 at Z ≈ -1.485) along the chamber roof to the vessel. Main chamber and divertor connect only through the **throat** between the nose and the inclined inner wall, which is at least **0.183 m** wide.
- **Divertor chamber:** the inclined wall T1–T3 runs from (0.336, -1.306) to (1.09, -2.06). T4 is the flat floor at Z = -2.06 (R 1.09–1.35). T5 is the inclined Super-X plate from (1.35, -2.06) to (1.73, -1.68), about 0.055 m thick.
- **Sub-divertor plenum behind T5:** bounded by Z = -2.169 and R = 2.0. It is open to the chamber only over the T5 tip, through a gap of about 0.13 m to the roof and 0.23–0.27 m to the wall. The SOLPS baratron gauge sits here at (1.9, -2.0); a second gauge is at the midplane, (1.9, 0).

SOLPS strike points: CD at (0.791, -1.760), on T2; ED at (1.112, -2.059), on T4; SXD at (1.439, -1.970), on T5.

## Cross-checks (stored under `crosscheck`)
- **FreeGSNKE "MAST-U-like" wall** (UKAEA via FusionComputingLab/freegsnke, LGPL-3.0). It was read only by disassembling the pickle opcodes; it was never unpickled. Its divertor and baffle surfaces match the EIRENE wall within 1.1 cm. The main chamber differs: FreeGSNKE follows the in-vessel armour, while EIRENE goes out to the vessel. The tile-gap notches in this wall set the T1/T2/T3 boundaries, at about (0.537, -1.507) and (0.905, -1.875).
- **FreeGS `MASTU()` limiter** (LGPL-3.0). Its vertices match in the divertor. Behind the baffle, however, it leaves the volume R ≈ 1.6–2.0, Z ≈ -1.08 to -1.56 open; EIRENE closes it at the roof.

## Pump
The cryopump marker is at about **(1.67, -1.93) ± 0.02 m**, in the plenum behind T5. It was digitised from Havlíčková et al., PPCF 57 (2015) 115001, Fig. 7 (UKAEA preprint CCFE-PR(15)52, free to view, UKAEA copyright). It is a symbol, not a surface.

Reported pumping speeds:
- Havlíčková et al. used 42 m³/s.
- Xia et al. (IAEA FEC 2025) used 50 m³/s for the cryopump, plus 10.7 m³/s for wall + turbo pumping.

According to Xia (taken from a search summary, not verified), the lower cryopump was first used in MU04, so it was off for the Verhaegh MU02/03 shots.

## Gaps and caveats
- The SOLPS/EIRENE baffle is gas-tight. Real leakage paths (tile gaps, coil-case gaps, ports) are absent, consistent with Havlíčková's statement that "only the leakage through the divertor throat" is modelled.
- The T1/T2/T3 numbering is inferred: some papers put the CD strike on T3, while the EFIT++ (EPS 2022) paper puts it on T2.
- Divertor coil cases are not modelled as separate obstacles. The model is axisymmetric only, with no toroidal tile shaping or ports. The real cryopump geometry is not included.
- No CAD-grade public wall was found. FAIR-MAST covers MAST, not MAST-U.

Files:
- `mastu_wall.json` — the geometry described above.
- `mastu_wall.png` — diagnostic plot.
- `mastu_wall_extract.py` — rebuilds the JSON. Run it with `python3 -E mastu_wall_extract.py <workdir>`.
- `src/mastu_wall/` — downloads: the FreeGS `machine.py`, the FreeGSNKE pickles and licences, and the Havlíčková 2015 and Myatra 2024 preprints (Myatra was not used).
