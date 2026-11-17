"""Score models against TCV-X21 with the dataset's own Ricci distance d (Oliveira et al. NF 2022).

d = sqrt(mean((exp - sim)^2 / (err_exp^2 + err_sim^2))), simulation cubic-interpolated onto the probe
positions, experiment cropped to the simulation's range (as tcvx21.quant_validation does).
d < 1: agreement within errors; the published turbulence-code values are in validation_table.tex.

  python3 tcvx21_score.py check            # reproduce the published d for GBS/GRILLIX/TOKAM3X
  python3 tcvx21_score.py score [rmin rmax] # all models on target observables over rmin..rmax cm
"""
import json, sys, os
import numpy as np, h5py
from scipy.interpolate import interp1d

X21 = os.path.expanduser("~/Projects/ext/TCV-X21")
UNIT = {b"centimeter": 1e-2, b"meter": 1.0}
OBS = [("LFS-LP", "density"), ("LFS-LP", "electron_temp"), ("LFS-LP", "jsat"), ("LFS-IR", "q_parallel"), ("FHRP", "density"), ("FHRP", "electron_temp")]
CODES = {"GBS": "GBS_2021/GBS_{}_field.nc", "GRILLIX": "GRILLIX_2021/GRILLIX_{}_field.nc", "TOKAM3X": "TOKAM3X_2021/TOKAM3X_{}_field.nc"}


def read(path, diag, obs):
    """(r [cm], value, error) from a TCV-X21 netCDF observable; NaNs dropped."""
    f = h5py.File(path, "r")
    g = f[f"{diag}/observables/{obs}"]
    r = g["Rsep_omp"][()] * UNIT[g["Rsep_omp"].attrs["units"]] * 100
    v = g["value"][()]
    e = g["error"][()] if "error" in g else np.zeros_like(v)
    ok = np.isfinite(r) & np.isfinite(v) & np.isfinite(e)
    o = np.argsort(r[ok])
    return r[ok][o], v[ok][o], e[ok][o]


def distance(exp, sim, rmin=-np.inf, rmax=np.inf, kind="cubic"):
    (re, ve, ee), (rs, vs, es) = exp, sim
    m = (re > rs.min()) & (re < rs.max()) & (re > rmin) & (re < rmax)
    if m.sum() == 0:
        return np.nan, 0
    k = kind if len(rs) > 3 else "linear"
    v = interp1d(rs, vs, kind=k)(re[m])
    e = interp1d(rs, es, kind=k)(re[m])
    return float(np.sqrt(np.mean((ve[m] - v) ** 2 / (ee[m] ** 2 + e ** 2)))), int(m.sum())


def experiment(field, diag, obs):
    return read(f"{X21}/1.experimental_data/TCV_{field}_field.nc", diag, obs)


def code(name, field, diag, obs):
    p = f"{X21}/2.simulation_data/{CODES[name].format(field)}"
    if not os.path.exists(p):
        return None
    try:
        return read(p, diag, obs)
    except KeyError:
        return None


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    if mode == "check":
        for field in ["forward", "reversed"]:
            for diag, obs in OBS:
                row = []
                for c in CODES:
                    s = code(c, field, diag, obs)
                    row.append(f"{c}={distance(experiment(field, diag, obs), s)[0]:.3g}" if s is not None else f"{c}=—")
                print(f"{field:8s} {diag:7s} {obs:14s} " + "  ".join(row))


# ---------------------------------------------------------------------------------------------
# Models with the same inputs per flux tube: measured upstream n_u, T_u (FHRP fits) and traced L.
E, MI = 1.602e-19, 2 * 1.6726e-27
KAPPA = 2390.0 / (0.672 + 0.076 * np.sqrt(1.5) + 0.252 * 1.5)  # Spitzer-Harm with Z_eff 1.5, as Leg1D
GAMMA = 7.0
SCR = os.environ.get("TCV_SCR", "/tmp/claude-1001/-home-sl8rv/16fedb09-2597-4f4a-b43b-861bb9701422/scratchpad/v2")


def two_point(nu, Tu, L, fmom=0.0, fpow=0.0):
    """Basic Stangeby two-point model (T_i = T_e, Bohm sheath gamma 7, conduction-limited upstream).
    Unknowns T_t, n_t, q: sheath q(1-fpow) = gamma n_t T_t c_s; 2 n_t T_t = (1-fmom) n_u T_u;
    q = (2/7) kappa (T_u^3.5 - T_t^3.5) / L. Root-solve in T_t."""
    from scipy.optimize import brentq
    def resid(Tt):
        nt = (1 - fmom) * nu * Tu / (2 * Tt)
        q_sheath = GAMMA * nt * Tt * E * np.sqrt(2 * E * Tt / MI) / (1 - fpow)
        q_cond = (2 / 7) * KAPPA * (Tu ** 3.5 - Tt ** 3.5) / L
        return q_sheath - q_cond
    Tt = brentq(resid, 1e-3, Tu * (1 - 1e-9))
    nt = (1 - fmom) * nu * Tu / (2 * Tt)
    cs = np.sqrt(2 * E * Tt / MI)
    return dict(Tt=Tt, nt=nt, jsat=E * nt * cs, qt=GAMMA * nt * Tt * E * cs)


TARGET = [("LFS-LP", "density", "nt"), ("LFS-LP", "electron_temp", "Tt"), ("LFS-LP", "jsat", "jsat"), ("LFS-IR", "q_parallel", "qt")]


def model_profiles(field):
    leg = json.load(open(f"{SCR}/tcv_{field}.json"))["rows"]
    r = np.array([x["rcm"] for x in leg])
    out = {"Leg1D": {k: np.array([x[k] for x in leg]) for k in ["Tt", "nt", "jsat", "qt"]}}
    for w in ["0.02", "0.05", "0.1"]:  # open-divertor neutral escape widths (m), a scan, all reported
        p = f"{SCR}/tcv_{field}_w{w}.json"
        if os.path.exists(p):
            lw = json.load(open(p))["rows"]
            assert [x["rcm"] for x in lw] == list(r), "tube sets differ"
            out[f"Leg1D-w{w}"] = {k: np.array([x[k] for x in lw]) for k in ["Tt", "nt", "jsat", "qt"]}
    for fi in ["0.5", "0.3"]:  # two-temperature Leg1D (+ 5 cm escape), ion share of the SOL power
        p = f"{SCR.replace('/v2', '/v4')}/tcv2T_{field}_fi{fi}.json"
        if os.path.exists(p):
            lw = json.load(open(p))["rows"]
            if [x["rcm"] for x in lw] == list(r):
                out[f"Leg1D-2T-fi{fi}"] = {k: np.array([x[k] for x in lw]) for k in ["Tt", "nt", "jsat", "qt"]}
    p = f"{SCR.replace('/v2', '/n2d')}/tcv_{field}.json"   # 2-D neutrals (geometric escape), single T
    if os.path.exists(p):
        lw = json.load(open(p))["rows"]
        if [x["rcm"] for x in lw] == list(r):
            out["Leg1D-n2D"] = {k: np.array([x[k] for x in lw]) for k in ["Tt", "nt", "jsat", "qt"]}
    # EXTRA="name=path_with_{field},...": additional model variants (same tube set required).
    for spec in filter(None, os.environ.get("EXTRA", "").split(",")):
        name, tmpl = spec.split("=", 1)
        p = tmpl.format(field=field)
        if os.path.exists(p):
            lw = json.load(open(p))["rows"]
            if [x["rcm"] for x in lw] == list(r):
                out[name] = {k: np.array([x[k] for x in lw]) for k in ["Tt", "nt", "jsat", "qt"]}
    tp = [two_point(x["nu"], x["Tu"], x["L"]) for x in leg]
    out["2PM"] = {k: np.array([t[k] for t in tp]) for k in ["Tt", "nt", "jsat", "qt"]}
    # Synthetic Langmuir-probe density: the LP n_e is inferred from j_sat and T_e assuming T_i = T_e, so the
    # models are compared the same way (identical to n_t for single-T models; for two-T it differs because
    # cold target ions lower c_s). Added 2026-11-16 when two-T became the default.
    for prof in out.values():
        prof["nt"] = prof["jsat"] / (E * np.sqrt(2 * E * np.maximum(prof["Tt"], 1e-3) / MI))
    return r, out


def score(rmin, rmax):
    rows = []
    for field in ["forward", "reversed"]:
        r, models = model_profiles(field)
        for diag, obs, key in TARGET:
            exp = experiment(field, diag, obs)
            keep = exp[2] > 0
            exp = tuple(a[keep] for a in exp)
            res = {}
            for name, prof in models.items():
                res[name] = distance(exp, (r, prof[key], np.zeros_like(r)), rmin, rmax)
            for c in CODES:
                s = code(c, field, diag, obs)
                if s is not None:
                    res[c] = distance(exp, s, rmin, rmax)
            rows.append(dict(field=field, diag=diag, obs=obs, d={k: v[0] for k, v in res.items()}, n={k: v[1] for k, v in res.items()}))
            print(f"{field:8s} {diag:6s} {obs:13s} " + "  ".join(f"{k}={v[0]:.2f}" for k, v in res.items()) + f"   (N={res['Leg1D'][1]})")
    return rows


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "score":
    rmin = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
    rmax = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
    rows = score(rmin, rmax)
    json.dump(rows, open(f"{SCR}/tcvx21_scores.json", "w"), indent=1)
