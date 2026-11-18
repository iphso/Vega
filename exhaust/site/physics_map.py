"""The physics-map figure: an idealised lower single-null divertor, each process coloured by how well it is
validated. The flux surfaces are contours of a real flux function (a distributed plasma current plus a divertor
coil below the targets), so the separatrix, X-point and legs are geometrically consistent. Prints the <svg> to stdout."""
import numpy as np
import contourpy
from matplotlib.path import Path

G, A, R, AX, INK, MU, BG = "#7ee0a8", "#ffcf6e", "#ff7a7a", "#5a6472", "#e3e8ee", "#8b95a3", "#161b22"
CX, CY = 380.0, 195.0

# ---------------------------------------------------------------- flux function
wires = [(CX + 46 * np.cos(t), CY + 68 * np.sin(t), 1 / 12) for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
YC, IC = 640.0, 1.3  # divertor coil, below the targets and outside the vessel


def psi(x, y):
    p = sum(I * np.log(np.hypot(x - a, y - b) + 1e-9) for a, b, I in wires)
    return p + IC * np.log(np.hypot(x - CX, y - YC) + 1e-9)


ys = np.linspace(CY + 80, YC - 20, 20001)
yx = ys[np.argmin(np.abs(np.gradient(psi(CX, ys), ys)))]
PX = psi(CX, yx)

# ---------------------------------------------------------------- wall (vessel + closed divertor), symmetric about CX
half = [(CX, 82), (445, 90), (490, 118), (508, 165), (512, 230), (502, 300), (486, 345),  # outer wall
        (470, 392), (488, 452),                                                          # outer baffle
        (510, 470), (446, 512),                                                          # outer target plate
        (CX + 16, 512), (CX + 16, 534)]                                                  # duct to the pump
wall = half + [(2 * CX - x0, y0) for x0, y0 in reversed(half[1:])]
dome = [(CX, 438), (412, 458), (420, 504), (340, 504), (348, 458)]
wpath, dpath = Path(wall + [wall[0]], closed=True), Path(dome + [dome[0]], closed=True)

x = np.linspace(200, 560, 721)
y = np.linspace(70, 540, 941)
X, Y = np.meshgrid(x, y)
P = psi(X, Y)
pts = np.c_[X.ravel(), Y.ravel()]
inside = wpath.contains_points(pts).reshape(X.shape) & ~dpath.contains_points(pts).reshape(X.shape)
gen = contourpy.contour_generator(x, y, np.ma.masked_array(P, ~inside))


def d(line):
    return "M" + "L".join(f"{p:.1f} {q:.1f}" for p, q in line[:: max(1, len(line) // 160)]) + f"L{line[-1][0]:.1f} {line[-1][1]:.1f}"


def poly(p):
    return "M" + "L".join(f"{u:.0f} {v:.0f}" for u, v in p) + "Z"


def on_tube(dl, near):
    """The point of the flux tube PX + dl closest to `near`, so leader lines end on a drawn line."""
    l = max(gen.lines(PX + dl), key=len)
    k = np.argmin(np.hypot(l[:, 0] - near[0], l[:, 1] - near[1]))
    return l[k]


o = []
a = o.append
a('<svg viewBox="0 0 760 570" role="img" aria-label="Physics map: strong along field lines, weak where gas meets walls and pumps" '
  'font-family="IBM Plex Sans, system-ui, sans-serif" font-size="13">')
a(f'<defs><marker id="xf" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="{A}"/></marker>'
  f'<radialGradient id="gas"><stop offset="0" stop-color="{R}" stop-opacity="0.34"/><stop offset="1" stop-color="{R}" stop-opacity="0"/></radialGradient>'
  f'<radialGradient id="front"><stop offset="0" stop-color="{G}" stop-opacity="0.95"/><stop offset="1" stop-color="{G}" stop-opacity="0"/></radialGradient>'
  f'<clipPath id="vessel"><path d="{poly(wall)}"/></clipPath></defs>')
a(f'<text x="20" y="28" font-size="16" font-weight="600" fill="{INK}">Strong along field lines, weak where gas meets walls and pumps</text>')
a(f'<text x="20" y="48" font-size="12" fill="{MU}">Idealised lower single-null divertor. Colour shows how well each part of the model is validated.</text>')
lx = 20
for c, t, dash in [(G, "Validated", False), (A, "Set by inputs", False), (R, "Weak or open", False), (AX, "Not modelled", True)]:
    a(f'<rect x="{lx}" y="60" width="13" height="13" rx="3" fill="{"none" if dash else c}" fill-opacity="0.25" stroke="{c}" stroke-width="1.5"'
      f'{" stroke-dasharray=" + chr(34) + "3 2" + chr(34) if dash else ""}/><text x="{lx + 19}" y="71" font-size="12" fill="{INK}">{t}</text>')
    lx += 19 + 6.6 * len(t) + 20

# vessel, divertor gas (clipped to the vessel), dome
a(f'<path d="{poly(wall)}" fill="{BG}" stroke="#3a424d" stroke-width="5" stroke-linejoin="round"/>')
a('<g clip-path="url(#vessel)">')
for cx, cy, rx, ry in [(296, 492, 58, 40), (464, 492, 58, 40), (CX, 522, 46, 26)]:
    a(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="{ry}" fill="url(#gas)"/>')
a('</g>')
a(f'<path d="{poly(dome)}" fill="#2a313b" stroke="#3a424d" stroke-width="3" stroke-linejoin="round"/>')
# core (not modelled)
for k, dl in enumerate([-0.20, -0.12, -0.05]):
    for l in gen.lines(PX + dl):
        if l[:, 1].max() < yx:
            a(f'<path d="{d(l)}Z" fill="{"#1f252d" if k == 0 else "none"}" stroke="{AX}" stroke-width="1" stroke-dasharray="3 3"/>')
a(f'<text x="{CX:.0f}" y="{CY + 4:.0f}" text-anchor="middle" font-size="12" fill="{MU}">core</text>')
# scrape-off layer flux tubes (validated along the field), then the separatrix and X-point
for dl, op in [(0.10, 0.35), (0.065, 0.5), (0.035, 0.7), (0.012, 0.9)]:
    for l in gen.lines(PX + dl):
        if len(l) > 40:
            a(f'<path d="{d(l)}" fill="none" stroke="{G}" stroke-opacity="{op}" stroke-width="1.6"/>')
for l in gen.lines(PX + 1e-4):
    a(f'<path d="{d(l)}" fill="none" stroke="{INK}" stroke-width="1.6"/>')
a(f'<circle cx="{CX:.0f}" cy="{yx:.1f}" r="3" fill="{INK}"/>')
fx, fy = on_tube(0.035, (470, 452))
a(f'<ellipse cx="{fx:.0f}" cy="{fy:.0f}" rx="15" ry="11" fill="url(#front)"/>')
for x0, x1 in [(CX + 66, CX + 108), (CX - 66, CX - 108)]:
    a(f'<path d="M{x0:.0f} {CY:.0f}L{x1:.0f} {CY:.0f}" stroke="{A}" stroke-width="2.5" marker-end="url(#xf)"/>')
a(f'<text x="{CX:.0f}" y="552" text-anchor="middle" font-size="11" fill="{R}">pump</text>')


# ---------------------------------------------------------------- callouts: left = gas and walls, right = along the field
def callout(side, y, c, name, line, tx, ty):
    bx, bw = (20, 214) if side == "L" else (526, 214)
    a(f'<rect x="{bx}" y="{y}" width="{bw}" height="48" rx="7" fill="{c if c else "none"}" fill-opacity="0.10" stroke="{c or AX}" stroke-width="1.4"'
      f'{"" if c else " stroke-dasharray=" + chr(34) + "4 3" + chr(34)}/>')
    a(f'<text x="{bx + 11}" y="{y + 20}" font-weight="600" fill="{INK}">{name}</text><text x="{bx + 11}" y="{y + 37}" font-size="11" fill="{MU}">{line}</text>')
    ex = bx + bw if side == "L" else bx
    kx = ex + (14 if side == "L" else -14)
    a(f'<path d="M{ex} {y + 24}L{kx} {y + 24}L{tx:.0f} {ty:.0f}" fill="none" stroke="{AX}" stroke-width="1"/><circle cx="{tx:.0f}" cy="{ty:.0f}" r="2.5" fill="{c or AX}"/>')


callout("L", 96, None, "Core plasma", "Not modelled; P_sep is an input", CX - 20, CY - 50)
callout("L", 160, A, "Cross-field transport", "Prescribed: λq, D⊥, χ⊥", CX - 100, CY)
callout("L", 300, R, "Baffles and sidewalls", "Super-X fronts ~3x too mobile", 278, 420)
callout("L", 362, R, "Divertor neutral gas", "2-D diffusion; misses Kallenbach link", 300, 494)
callout("L", 424, R, "D₂ molecules", "Coupled runs not converged", 352, 514)
callout("L", 486, R, "Pumping", "~10⁴x below CFS's ~10²³ D/s", CX - 10, 540)
callout("R", 96, G, "Parallel transport", "Two-T flow: AUG, TCV, Hermes-3", *on_tube(0.035, (470, CY - 60)))
callout("R", 362, G, "Radiating front", "AUG nitrogen within error bars", *on_tube(0.035, (470, 452)))
callout("R", 424, G, "Sheath and target", "TCV-X21 passes; T_e 1.3–1.5x high", *on_tube(0.035, (488, 488)))
a('</svg>')
print("\n".join(o))
