# BASELINE 2026-11-17: current default (two-T, kinetic sheath, FI 0.3, consistent sheath) vs single-T (consistent sheath).
# Build the exhaust scorecard datasets (one JSON {rows, meta} per comparison) from the sc1116 reruns.
# Run: python3 build_datasets.py   (needs numpy, scipy, h5py from user site-packages)
# Inputs: ~/Projects/stonelab-runs/exhaust-scorecard/sc1116/{ghost,consistent}/*, hermes.json, physics/*,
#         Vega-exhaust exhaust/validation (TCV-X21 scorer + data, MAST-U data, AUG/JET onset data).
import json, os, re, sys, subprocess, numpy as np
HOME = os.path.expanduser('~')
B = f'{HOME}/Projects/stonelab-runs/exhaust-scorecard/sc1116'
V = f'{HOME}/Projects/Vega-exhaust/exhaust/validation'
OUT = f'{B}/datasets_baseline'; os.makedirs(OUT, exist_ok=True)
SHA = open(f'{B}/STONELAB_SHA').read().strip()
CODE = open(__file__).read()
def bench(s):
    d = json.load(open(f'{B}/{s}/bench.json')); return d['points'] if isinstance(d, dict) else d
SH = {'consistent': 'ours (single-T)', 'twot': 'ours (two-T, default)'}
SH1 = {'consistent': 'ours'}  # code-to-code rows: the Leg1D bench + slab already ran two-T (TWOT=1)
D2 = f'{B}/twot_default'; FX = f'{B}/twot_fix'
def aug_logs(s):
    if s == 'twot': return [(m.group(1), f'{FX}/{f}') for f in sorted(os.listdir(FX)) for m in [re.match(r'aug_fi0\.3_([0-9.e]+)\.log', f)] if m]
    return [(m.group(1), f'{B}/{s}/{f}') for f in sorted(os.listdir(f'{B}/{s}')) for m in [re.match(r'aug_([0-9.e]+)\.log', f)] if m]
TCV = {'consistent': f'{B}/consistent/tcv2d_{{field}}.json', 'twot': f'{FX}/tcv2d_{{field}}_fi0.3.json'}
MU = {'consistent': f'{B}/consistent/mastu_{{k}}.json', 'twot': f'{D2}/mastu_{{k}}.json'}
PH = {'consistent': lambda n: f'{B}/physics/{n}_consistent.json', 'twot': lambda n: f'{D2}/physics/{n}.json'}

def num(x):
    if x is None: return None
    x = float(x); return x if np.isfinite(x) else None

def write(name, rows, inputs, note):
    meta = [{'label': 'build_datasets.py', 'value': CODE, 'type': 'code', 'lang': 'python'},
            {'label': 'StoneLab commit', 'value': SHA}, {'label': 'Inputs', 'value': inputs}, {'label': 'Note', 'value': note}]
    json.dump({'rows': rows, 'meta': meta}, open(f'{OUT}/{name}.json', 'w'))
    print(f'{name}: {len(rows)} rows')

def wall(log, name=None):
    t = open(log, errors='ignore').read()
    m = re.findall(r'WALL (?:(\S+) )?([0-9.]+) s', t) or re.findall(r'WALL ()([0-9.]+)', t)
    return float(m[-1][1]) if m else None

# ---- 1. Hermes-3 argon front vs c_Ar (code-to-code) ----
H = json.load(open(f'{B}/hermes.json'))['bench2']
rows = [dict(code='Hermes-3', cz=h['cz'], front=num(h['front']), Tu=num(h['Tu']), Tt=num(h['Tt']), wall_s=h['wall_s'], aborted=h['aborted']) for h in H]
for s in ['consistent']:
    for p in bench(s):
        rows.append(dict(code=SH1[s], cz=round(p['cz'] * 100, 5), front=num(p['front']), Tu=num(p.get('upstreamTemp')), Tt=num(p.get('targetTemp')), wall_s=None, aborted=False))
write('argon_front', rows, 'Hermes-3 bench2 dumps (~/Projects/ext/h3work/bench2, ramp_cz*), Leg1D traceFront bench-front.ts TWOT=1 KZ=2.17',
      'Uniform 30 m tube, n_u 1.5e19, 50 MW/m2 over first 10 m. Front = distance of the 5 eV point from the target. Hermes 3% fixed run aborted (SNES); its ramp_cz3.00 is used.')

# ---- 2. Runtime vs agreement ----
def interp_front(s, cz):
    tr = sorted((p['cz'] * 100, p['front']) for p in bench(s))
    for (c1, f1), (c2, f2) in zip(tr, tr[1:]):
        if c1 <= cz <= c2 and c2 > c1: return f1 + (f2 - f1) * (cz - c1) / (c2 - c1)
hz = [h for h in H if not h['aborted'] and h['front'] > 1]
rt = []
herm_total = sum(h['wall_s'] for h in H if h['wall_s'])
for s in ['consistent']:
    errs = [abs(interp_front(s, h['cz']) - h['front']) for h in hz]
    rt.append(dict(case='Argon front trace, 30 m tube', code=SH1[s], wall_s=wall(f'{B}/{s}/bench.log'), points=len(bench(s)), mean_abs_front_err_m=float(np.mean(errs)), max_abs_front_err_m=float(np.max(errs))))
rt.append(dict(case='Argon front trace, 30 m tube', code='Hermes-3', wall_s=herm_total, points=len(H), mean_abs_front_err_m=0.0, max_abs_front_err_m=0.0))
rt.append(dict(case='2-D slab transport, 20 tubes', code='Hermes-3', wall_s=(1 * 3600 + 21 * 60 + 15) + (1 * 3600 + 0 * 60 + 35), points=1, mean_abs_front_err_m=None, max_abs_front_err_m=None))
for s in ['consistent']:
    rt.append(dict(case='2-D slab transport, 20 tubes', code=SH1[s], wall_s=wall(f'{B}/{s}/slab.log'), points=1, mean_abs_front_err_m=None, max_abs_front_err_m=None))
write('runtime', rt, 'Hermes BOUT.log.0 run start/finish stamps; Leg1D /usr/bin/time wall clock',
      'Hermes: single thread, 13 cases run concurrently on a 32-core box under other load, so wall time per case is an upper bound on its own cost. Slab Hermes time = run.log 1:00:35 + run3.log 1:21:15 (two restarts after a crash; 13 outputs, last drift 1.6e-3 per output, not fully steady). Front errors compare at the 9 Hermes points with a front above 1 m.')

# ---- 3. Slab profiles vs Hermes-3 ----
rows = []
for s in ['consistent']:
    txt = subprocess.run([sys.executable, f'{HOME}/Projects/ext/h3work/slab/compare.py', f'{B}/slabcmp_{s}'], capture_output=True, text=True, cwd=HOME).stdout
    for line in txt.splitlines():
        m = re.match(r'\s*([0-9.]+) \|(.*)', line)
        if not m: continue
        cols = [c.split('/') for c in m.group(2).split('|')]
        names = ['n_u', 'Te_u', 'Ti_u', 'n_t', 'Te_t', 'Gamma_t']
        for nm, (h, l) in zip(names, cols):
            if s == 'consistent': rows.append(dict(r_mm=float(m.group(1)), quantity=nm, code='Hermes-3', value=float(h)))
            rows.append(dict(r_mm=float(m.group(1)), quantity=nm, code=SH1[s], value=float(l)))
write('slab', rows, 'ext/h3work/slab/s_D0.2_chi0.5 (Hermes-3 output 13) vs Sol2D slab-bench.ts', 'Units: n in 1e19 m^-3, T in eV, Gamma_t in 1e23 m^-2 s^-1. Target values at the sheath face for both codes.')

# ---- 4. AUG #39520 onset vs density ----
rows = []
for s in ['twot', 'consistent']:
    for nu, path in aug_logs(s):
        t = open(path).read(); r = re.search(r'RESULT c_N = ([0-9.]+) %.*?fmom=([0-9.]+)', t, re.S)
        if r: rows.append(dict(model=SH[s], n_u=float(nu) / 1e19, c_N=float(r.group(1)), f_mom=float(r.group(2))))
for n in np.linspace(2.5, 5.5, 13):  # Henderson 2021 eq. 4 at #39520: P_div,outer = P_sep/2.37 = 2.32 MW, I_p 1 MA
    rows.append(dict(model='AUG regression (Henderson 2021 eq. 4)', n_u=float(n), c_N=float(28.22 * (5.5 / 2.37) ** 1.19 * n ** -2.77 * 1.0 ** 0.69), f_mom=None))
rows.append(dict(model='Extended Lengyel (Body 2025)', n_u=3.3, c_N=3.8, f_mom=0.58))
rows.append(dict(model='Measured #39520', n_u=3.3, c_N=2.0, f_mom=None, c_lo=1.5, c_hi=2.5))
write('aug_onset', rows, 'aug-39520.ts per n_u (env LEG_SHEATH); data/detachment_onset_aug_jet.json',
      'Ours: c_N at which the outer target reaches T_e = 2 eV, N:Ar 20:1, inputs matched to the extended-Lengyel run. n_u in 1e19 m^-3, c_N in %. The measured n_sep 3.3e19 is itself inferred from p_div. The regression line is the multi-shot AUG fit evaluated at this shot\'s power and current, not a measurement.')

# ---- 5. TCV-X21 profiles and distances ----
sys.path.insert(0, V)
rows, drows = [], []
for s in ['twot', 'consistent']:
    os.environ['TCV_SCR'] = f'{B}/consistent'; os.environ['EXTRA'] = f'ours={TCV[s]}'
    if 'tcvx21_score' in sys.modules: del sys.modules['tcvx21_score']
    import tcvx21_score as T
    for field in ['forward', 'reversed']:
        r, models = T.model_profiles(field)
        for diag, obs, key in T.TARGET:
            e = T.experiment(field, diag, obs); keep = e[2] > 0; e = tuple(a[keep] for a in e)
            cand = {SH[s]: (r, models['ours'][key])}
            if s == 'twot':
                cand['Two-point model'] = (r, models['2PM'][key])
                for c in T.CODES:
                    sc = T.code(c, field, diag, obs)
                    if sc is not None: cand[c] = (sc[0], sc[1])
                for x, y, er in zip(*e): rows.append(dict(field=field, obs=obs, code='TCV measured', r_cm=num(x), value=num(y), err=num(er)))
            for name, (x, y) in cand.items():
                d = T.distance(e, (np.asarray(x), np.asarray(y, float), np.zeros(len(x))), 0.2, 3.0)[0]
                drows.append(dict(field=field, obs=obs, code=name, d=num(d)))
                for xi, yi in zip(x, y): rows.append(dict(field=field, obs=obs, code=name, r_cm=num(xi), value=num(yi), err=None))
write('tcv_profiles', rows, 'TCV-X21 dataset (~/Projects/ext/TCV-X21), tcvx21_score.py, tcv-neutrals.ts MATCH=1 (2-D neutrals)', 'Outer-target profiles vs radius at the midplane (cm). Units as in the TCV-X21 files (SI).')
write('tcv_distance', drows, 'tcvx21_score.distance over r = 0.2-3 cm', 'TCV-X21 Ricci distance d per observable (lower is better; ~1 = within the experimental error).')

# ---- 6. MAST-U fronts vs Greenwald fraction ----
E = json.load(open(f'{V}/data/front_sensitivity_mastu.json'))['configurations']
names = {'SXD': 'MAST-U Super-X divertor (SXD)', 'ED': 'MAST-U Elongated divertor (ED)', 'CD': 'MAST-U Conventional divertor (CD), outer leg'}
rows = []
for k, v in names.items():
    for c in E:
        if c['name'] != v: continue
        for p in c['front_vs_control']:
            if 'Greenwald' in p['control_name'] or p['control_name'] == 'f_GW':
                rows.append(dict(shape=k, code='MAST-U measured', f_GW=num(p['control_value']), front_pol_m=num(p['front_value']), err=num(p.get('front_err'))))
cal = {}
for s in ['twot', 'consistent']:
    P = {k: json.load(open(MU[s].format(k=k)))['points'] for k in names}
    n = np.array([p['nu'] for p in P['CD']], float); f = np.array([np.nan if p['frontPol'] is None else p['frontPol'] for p in P['CD']], float)
    g = np.isfinite(f); kcal = float(np.interp(0.02, f[g], n[g])) / 40.0; cal[s] = kcal
    for k in names:
        for p in P[k]:
            if p['frontPol'] is None: continue
            rows.append(dict(shape=k, code=SH[s], f_GW=p['nu'] / kcal, front_pol_m=num(p['frontPol']), err=None, n_u=p['nu']))
write('mastu_front', rows, 'Verhaegh et al. MAST-U shaping data (data/front_sensitivity_mastu.json), mastu-neutrals.ts CC=0.03 (2-D neutrals, SOLPS rings 21-27)',
      f"One stated calibration: our conventional-divertor onset (front 2 cm off the target) is placed at the measured f_GW 40 %; n_u = k f_GW maps all other points (k = {cal['twot']:.3e} two-T, {cal['consistent']:.3e} single-T). Super-X and elongated curves are predictions.")

# ---- 7. Physics checks ----
P = f'{B}/physics'
rows = []
for s in ['twot', 'consistent']:
    for x in json.load(open(PH[s]('grid'))): rows.append(dict(check='grid', code=SH[s], cells=x['cells'], Tt=x['Tt'], converged=x['converged']))
    for x in json.load(open(PH[s]('ramp'))): rows.append(dict(check='ramp', code=SH[s], n_u=x['nu'], Tt=x['Tt'], n_t=x['nt'], flux=x['flux'], resid=x['resid'], converged=x['converged']))
    tp = PH[s]('tpm3e19')
    if os.path.exists(tp):
        for x in json.load(open(tp)):
            pred = (x['Tt'] ** 3.5 + 3.5 * x['q'] * x['L'] / 2390) ** (2 / 7)
            rows.append(dict(check='tpm', code=SH[s], L=x['L'], q=x['q'], Tu=x['Tu'], Tt=x['Tt'], Tu_conduction=pred, resid=x['resid'], converged=x['converged']))
write('physics', rows, 'scorecard-physics.ts grid / ramp / tpm (NU 3e19), env LEG_SHEATH',
      'grid: 30 m tube, q 50 MW/m2, n_u 1.5e19, target T vs cell count. ramp: 30 m, 50 MW/m2, deuterium only. tpm: T_u vs the conduction integral T_u^3.5 = T_t^3.5 + 3.5 q L / kappa0 (kappa0 2390) from Leg1D\'s own T_t.')
