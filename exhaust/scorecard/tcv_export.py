# Export TCV-X21 target profiles (experiment, ours, 2PM, turbulence codes) for the scorecard page.
import sys, os, json, numpy as np
sys.path.insert(0, os.path.expanduser('~/Projects/Vega-exhaust/exhaust/validation'))
B = os.path.expanduser('~/Projects/stonelab-runs/exhaust-scorecard/sc1116')
os.environ['TCV_SCR'] = B + '/consistent'
os.environ['EXTRA'] = f'ours={B}/consistent/tcv2d_{{field}}.json'
import tcvx21_score as T
L = lambda a: [None if (x is None or not np.isfinite(x)) else float(x) for x in np.asarray(a, dtype=float)]
out = {}
for field in ['forward', 'reversed']:
    r, models = T.model_profiles(field)
    for diag, obs, key in T.TARGET:
        e = T.experiment(field, diag, obs); keep = e[2] > 0
        row = {'exp': {'r': L(e[0][keep]), 'v': L(e[1][keep]), 'err': L(e[2][keep])}, 'models': {}}
        for name in ['ours', '2PM']:
            row['models'][name] = {'r': L(r), 'v': L(models[name][key])}
        for c in T.CODES:
            s = T.code(c, field, diag, obs)
            if s is not None: row['models'][c] = {'r': L(s[0]), 'v': L(s[1])}
        d = {k: T.distance(e if False else tuple(a[keep] for a in e), (np.asarray(m['r']), np.asarray(m['v'], dtype=float), np.zeros(len(m['r']))), 0.2, 3.0)[0] for k, m in row['models'].items()}
        row['d'] = {k: float(v) for k, v in d.items()}
        out[f'{field}/{obs}'] = row
json.dump(out, open(B + '/tcv_profiles.json', 'w'))
print({k: {m: round(v, 2) for m, v in r['d'].items()} for k, r in out.items()})
