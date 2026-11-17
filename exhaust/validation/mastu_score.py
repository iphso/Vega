"""Score Leg1D front-vs-density curves for MAST-U SXD/ED/CD against Verhaegh et al. (digitised).

One calibration, stated: the model's CD onset (front leaves the target, front_pol >= 2 cm) is placed
at f_GW = 40 % (the measured CD onset); n_u = k f_GW then maps every other point. SXD and ED curves
and CD's slope are predictions. The model front is read on the rising (first) branch of n_u(front).
  python3 mastu_score.py <model_dir> <suffix e.g. _C0.03>
"""
import json, sys, numpy as np
mdir, suf = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""
E = json.load(open(__file__.replace("mastu_score.py", "data/front_sensitivity_mastu.json")))["configurations"]
names = {"SXD": "MAST-U Super-X divertor (SXD)", "ED": "MAST-U Elongated divertor (ED)", "CD": "MAST-U Conventional divertor (CD), outer leg"}
exp = {k: [(p["control_value"], p["front_value"], p.get("front_err") or 0.05) for c in E if c["name"] == v for p in c["front_vs_control"] if "Greenwald" in p["control_name"] or p["control_name"] == "f_GW"] for k, v in names.items()}
def curve(k):
    P = json.load(open(f"{mdir}/{k}{suf}.json"))["points"]
    n = np.array([p["cz"] if "cz" in p else p["nu"] for p in P], float); f = np.array([np.nan if p["frontPol"] is None else p["frontPol"] for p in P], float)
    good = np.isfinite(f); n, f = n[good], f[good]
    i = int(np.argmax(n)); return n[: i + 1], f[: i + 1]   # rising branch (front runs away beyond max n)
def front_at(k, nn):
    n, f = curve(k)
    # Below the scan's first density the front is only known if the curve is still attached there
    # (front can only retreat toward the target as n_u falls). Before 2026-11-16 this returned 0
    # even for curves already detached at n[0], scoring unscanned points as "front at target".
    if nn <= n[0]: return 0.0 if f[0] < 0.02 else float("nan")
    if nn >= n[-1]: return float("nan")  # beyond the turning point: no stable front below the X-point
    return float(np.interp(nn, np.maximum.accumulate(n), f))
nCD, fCD = curve("CD"); n_on = float(np.interp(0.02, fCD, nCD)); kcal = n_on / 40.0
print(f"calibration: CD onset n_u {n_on:.3e} <-> f_GW 40 %  =>  n_u = {kcal:.3e} x f_GW")
out = {}
for k in ["SXD", "ED", "CD"]:
    rows = [(fg, fe, front_at(k, kcal * fg), err) for fg, fe, err in exp[k]]
    ok = [r for r in rows if np.isfinite(r[2])]
    rms = float(np.sqrt(np.mean([(r[2] - r[1]) ** 2 for r in ok]))) if ok else float("nan")
    chi = float(np.sqrt(np.mean([((r[2] - r[1]) / r[3]) ** 2 for r in ok]))) if ok else float("nan")
    win = [r for r in ok if 38 <= r[0] <= 42]
    sl = lambda j: (win[-1][j] - win[0][j]) / (win[-1][0] - win[0][0]) if len(win) >= 2 else float("nan")
    out[k] = dict(rms=rms, d=chi, n_ok=len(ok), n=len(rows), slope_exp=sl(1), slope_model=sl(2))
    print(f"{k}: {len(ok)}/{len(rows)} points scored, RMS {rms:.3f} m, error-normalised d {chi:.2f}; slope f_GW 38-42 %: exp {sl(1):.4f}, model {sl(2):.4f} m/%")
if np.isfinite(out["CD"]["slope_model"]) and np.isfinite(out["SXD"]["slope_model"]):
    print(f"sensitivity ratio CD/SXD at 38-42 %: exp {out['CD']['slope_exp'] / out['SXD']['slope_exp']:.1f}, model {out['CD']['slope_model'] / out['SXD']['slope_model']:.1f}")
