# Extract Hermes-3 bench2 (argon front) and slab results + wall times -> hermes.json
import sys, json, os, re, glob, datetime
sys.argv=[sys.argv[0]]
src=open(os.path.expanduser('~/Projects/Vega-exhaust/exhaust/validation/hermes_compare.py')).read()
exec(src.split('def leg(')[0])   # defines hermes()
B=os.path.expanduser('~/Projects/ext/h3work/bench2')
def wall(logf):
    t=open(logf,errors='ignore').read()
    a=re.search(r'Run started at\s*:\s*(.+)',t); b=re.search(r'Run finished at\s*:\s*(.+)',t)
    if not (a and b): return None
    f='%a %b %d %H:%M:%S %Y'
    return (datetime.datetime.strptime(b.group(1).strip(),f)-datetime.datetime.strptime(a.group(1).strip(),f)).total_seconds()
rows=[]
for d in sorted(glob.glob(B+'/ar_n1.5_cz*')+glob.glob(B+'/ramp_cz*')):
    case=os.path.basename(d)
    if case.endswith('_isoN'): continue
    m=re.search(r'cz([0-9.]+)',case); cz=float(m.group(1))
    try: h=hermes(case)
    except Exception as e: print('skip',case,e); continue
    log=open(d+'/BOUT.log.0',errors='ignore').read()
    aborted=('Too many' in log) or ('SNES' in log and 'Abort' in log)
    rows.append(dict(case=case,cz=cz,front=float(h['front']),Tu=float(h['Tu']),Tt=float(h['Tt']),dTt=float(h['dTt']),closure=float(h['closure']),wall_s=wall(d+'/BOUT.log.0'),aborted=aborted))
    print(case,cz,round(h['front'],2),round(h['Tu'],1),round(h['Tt'],2),'wall',rows[-1]['wall_s'],'abort' if aborted else '')
json.dump(dict(bench2=rows,note='Hermes-3 single thread, nout 100; wall times measured with 13 cases running concurrently on a 32-core box under other load'),open(os.path.expanduser('~/Projects/stonelab-runs/exhaust-scorecard/sc1116/hermes.json'),'w'),indent=1)
