"""The physics-map figure (idealised divertor, processes coloured by validation status) as plain SVG,
same layout as the 17 Nov 2026 status-update diagram. Prints the <svg> to stdout."""
G, W, B, AX, INK, MU = "#7ee0a8", "#ffcf6e", "#ff7a7a", "#5a6472", "#e3e8ee", "#8b95a3"
o = []
a = o.append
a('<svg viewBox="0 0 760 632" role="img" aria-label="Physics map: strong along field lines, weak where gas meets walls and pumps" font-family="IBM Plex Sans, system-ui, sans-serif" font-size="13">')
a(f'<defs><marker id="xf" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="{W}"/></marker></defs>')
a(f'<text x="24" y="30" font-size="16" font-weight="600" fill="{INK}">Strong along field lines, weak where gas meets walls and pumps</text>')
a(f'<text x="24" y="50" font-size="12" fill="{MU}">Idealised lower single-null divertor. Colour shows how well each process is validated.</text>')
for x, c, t, dash in [(24, G, "Validated", None), (132, W, "Partial: set by inputs", None), (296, B, "Weak or open", None), (424, AX, "Out of scope", "3 2")]:
    fill = "none" if dash else c
    a(f'<rect x="{x}" y="64" width="14" height="14" rx="3" fill="{fill}" fill-opacity="0.25" stroke="{c}" stroke-width="1.5"{f" stroke-dasharray={chr(34)}{dash}{chr(34)}" if dash else ""}/><text x="{x+20}" y="75" font-size="12" fill="{INK}">{t}</text>')
a('<g transform="translate(0,24)">')
a(f'<path d="M289 418 L364 322 C262 300 236 186 284 122 C330 62 430 62 476 122 C524 186 498 300 396 322 L481 428" fill="none" stroke="{G}" stroke-width="2.5"/>')
a(f'<path d="M380 330 C280 310 255 190 300 135 C340 85 420 85 460 135 C505 190 480 310 380 330 Z" fill="#1c2128" stroke="{AX}" stroke-width="1.25" stroke-dasharray="4 3"/>')
a(f'<path d="M380 330 L305 430 M380 330 L465 440" fill="none" stroke="{AX}" stroke-width="1.25"/>')
a(f'<text x="380" y="205" text-anchor="middle" font-size="12" fill="{MU}">Core</text>')
a(f'<path d="M290 195 L250 190" stroke="{W}" stroke-width="2" marker-end="url(#xf)"/><path d="M470 198 L510 194" stroke="{W}" stroke-width="2" marker-end="url(#xf)"/>')
for cx, cy in [(300, 405), (466, 432)]:
    a(f'<ellipse cx="{cx}" cy="{cy}" rx="30" ry="16" fill="{B}" fill-opacity="0.15" stroke="{B}" stroke-width="1.25" stroke-dasharray="3 2"/>')
a(f'<circle cx="422" cy="385" r="8" fill="{G}" fill-opacity="0.5" stroke="{G}" stroke-width="1.5"/>')
a(f'<line x1="285" y1="415" x2="255" y2="345" stroke="{B}" stroke-width="3" stroke-linecap="round"/><line x1="485" y1="425" x2="520" y2="352" stroke="{B}" stroke-width="3" stroke-linecap="round"/>')
a(f'<path d="M325 445 L340 470 M445 455 L420 470" fill="none" stroke="{AX}" stroke-width="1.25"/>')
a(f'<line x1="285" y1="415" x2="325" y2="445" stroke="{G}" stroke-width="4" stroke-linecap="round"/><line x1="445" y1="455" x2="485" y2="425" stroke="{G}" stroke-width="4" stroke-linecap="round"/>')
a(f'<rect x="340" y="470" width="80" height="30" rx="6" fill="{B}" fill-opacity="0.12" stroke="{B}" stroke-width="1.5"/><text x="380" y="489" text-anchor="middle" font-size="12" fill="{INK}">Pump</text>')
for x1, y1, x2, y2 in [(214,116,330,160),(214,196,254,191),(214,284,268,377),(214,380,270,403),(214,468,298,421),(546,124,497,165),(546,220,430,385),(546,332,485,425),(546,446,420,485)]:
    a(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{AX}" stroke-width="1"/><circle cx="{x2}" cy="{y2}" r="2.5" fill="{AX}"/>')
boxes = [
    (24, 88, 56, None, "Core plasma", ["Not modelled; P_sep is an input"]),
    (24, 168, 56, W, "Cross-field transport", ["Prescribed (λq, D⊥, χ⊥)"]),
    (24, 248, 72, B, "Baffles and sidewalls", ["Missing: MAST-U Super-X", "fronts move ~3x too far"]),
    (24, 344, 72, B, "Divertor neutral gas", ["2-D diffusive; fails the", "Kallenbach pressure link"]),
    (24, 440, 56, B, "D₂ molecules", ["Coupled runs not converged"]),
    (546, 88, 72, G, "Parallel transport", ["Two-T conduction and flow;", "AUG, TCV, Hermes-3"]),
    (546, 184, 72, G, "Radiation and fronts", ["AUG nitrogen within error;", "Hermes-3 fronts to 0.4 m"]),
    (546, 296, 72, G, "Sheath and target", ["TCV-X21 profiles pass;", "T_e runs 1.3–1.5x high"]),
    (546, 410, 72, B, "Pumping, chamber gas", ["~10⁴x below the ~10²³ D/s", "CFS's design needs"]),
]
for x, y, h, c, name, lines in boxes:
    if c: a(f'<rect x="{x}" y="{y}" width="190" height="{h}" rx="8" fill="{c}" fill-opacity="0.12" stroke="{c}" stroke-width="1.5"/>')
    else: a(f'<rect x="{x}" y="{y}" width="190" height="{h}" rx="8" fill="none" stroke="{AX}" stroke-width="1.25" stroke-dasharray="4 3"/>')
    a(f'<text x="{x+12}" y="{y+24}" font-weight="600" fill="{INK}">{name}</text>')
    for k, l in enumerate(lines): a(f'<text x="{x+12}" y="{y+40+16*k}" font-size="12" fill="{MU}">{l}</text>')
a(f'<rect x="24" y="520" width="712" height="72" rx="8" fill="none" stroke="{AX}" stroke-width="1.25" stroke-dasharray="4 3"/>')
a(f'<text x="36" y="544" font-weight="600" fill="{INK}">Not in scope yet</text>')
a(f'<text x="36" y="562" font-size="12" fill="{MU}">Core transport and turbulence (cross-field transport is prescribed), drifts, ELMs and other transients,</text>')
a(f'<text x="36" y="578" font-size="12" fill="{MU}">impurity transport (argon is a fixed fraction), kinetic (Monte Carlo) neutrals, erosion and 3-D effects.</text>')
a('</g></svg>')
print("\n".join(o))
