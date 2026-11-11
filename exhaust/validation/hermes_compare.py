import h5py, numpy as np, json, glob, os, sys
B=os.path.expanduser(sys.argv[1] if len(sys.argv)>1 else '~/Projects/ext/h3work/bench2'); D=os.environ.get('LEGDIR', os.path.dirname(os.path.abspath(__file__))+'/v2')
def hermes(case):
    f=h5py.File(f'{B}/{case}/BOUT.dmp.0.nc','r'); g=2; ny=f['MYSUB'][()]
    N=f['Nnorm'][()]; T0=f['Tnorm'][()]; C=f['Cs0'][()]; rho=C/f['Omega_ci'][()]
    t=-1; nt=f['Ne'].shape[0]
    ne=f['Ne'][t,0,:,0]*N; Te=f['Pe'][t,0,:,0]/f['Ne'][t,0,:,0]*T0
    nv=f['NVd+'][t,0,:,0]/2*N*C
    dy=f['dy'][0,:]; J=f['J'][0,:]; gg=np.sqrt(f['g_22'][0,:])
    dl=dy*gg*rho; s=np.cumsum(dl)-dl/2; s-=s[g]-dl[g]/2; L=s[g+ny-1]+dl[g+ny-1]/2
    # Sheath (target-face) values: average of the last cell and the guard cell, as Hermes' sheath
    # boundary does -- comparable to Leg1D's face values (cell centres understate the Bohm flux).
    jl, jg = g+ny-1, g+ny
    ne_face=0.5*(ne[jl]+ne[jg]); Te_face=0.5*(Te[jl]+Te[jg])
    Tif_all=f['Pd+'][t,0,:,0]/f['Nd+'][t,0,:,0]*T0 if 'Pd+' in f else Te
    Ti_face=0.5*(Tif_all[jl]+Tif_all[jg])
    cs_face=np.sqrt(1.602e-19*(Te_face+Ti_face)/(2*1.6726e-27))
    nv_face=ne_face*max(cs_face, nv[jl]/ne[jl])  # Bohm: v_sheath = max(v, c_s)
    i=slice(g,g+ny); s,ne,Te,nv=s[i],ne[i],Te[i],nv[i]
    Ti=(f['Pd+'][t,0,:,0]/f['Nd+'][t,0,:,0]*T0)[i] if 'Pd+' in f else Te
    Tt=Te_face; nT=ne_face
    # Energy closure (lower bound on power out, per unit area): sheath with minimal gammas (4.5 e, 2.5 i),
    # bare 13.6 eV per recycled ionisation, plus integrated argon radiation. Must not exceed input.
    e=1.602e-19; Pin=5e7
    Prad=0.0
    if 'Rfixed_fraction_argon' in f:
        R=np.abs(f['Rfixed_fraction_argon'][t,0,:,0])*N*T0*e*f['Omega_ci'][()]; Prad=float(np.sum((R*dl)[i]))
    out_lb=nv[-1]*e*(4.5*Te[-1]+2.5*Ti[-1]) + 0.99*nv[-1]*13.6*e + Prad
    closure=out_lb/Pin
    # steadiness: compare last two outputs of Te at target
    Te2=f['Pe'][t-1,0,g+ny-1,0]/f['Ne'][t-1,0,g+ny-1,0]*T0
    fr=0.0
    if Tt<5:
        for k in range(ny-2,-1,-1):
            if Te[k]>=5: w=(5-Te[k+1])/(Te[k]-Te[k+1]); fr=L-(s[k+1]+w*(s[k]-s[k+1])); break
    return dict(Tiu=Ti[0], nt=nt, L=L, Tu=Te[0], nu=ne[0], Tt=Tt, ntgt=nT, flux=nv_face, front=fr, dTt=abs(Tt-Te2)/Tt, Ti_t=Ti[-1], closure=closure)
def leg(path, cz=None):
    d=json.load(open(path)); r=d if isinstance(d,dict) else (d[0] if cz is None else [x for x in d if abs(x['cz']-cz)<1e-6][0])
    g=r['diag']; return dict(Tiu=g.get('upstreamIonTemp',float('nan')),Tit=g.get('targetIonTemp',float('nan')),Tu=g['upstreamTemp'],Tt=g['targetTemp'],ntgt=g['targetDensity'],flux=g['targetFlux'],front=g['frontDistance'],conv=r['converged'])
rows=[]
for case in sorted(os.listdir(B)):
    if not os.path.exists(f'{B}/{case}/BOUT.dmp.0.nc'): continue
    try: h=hermes(case)
    except Exception as e: print(case,'unreadable',e); continue
    if case.startswith('ar'): cz=float(case.split('cz')[1])/100; l=leg(f'{D}/lhb_ar.json',cz)
    else: l=leg(f'{D}/lhb_ne{case.split("_")[1][1:]}e19.json')
    log=open(f'{B}/{case}/BOUT.log.0').read() if os.path.exists(f'{B}/{case}/BOUT.log.0') else ''
    done=('exit 0' in open(f'{B}/{case}/run.log').read()) and 'Aborting' not in log and 'Run finished' in log
    if 'Aborting' in log and log.rfind('Aborting')>log.rfind('Run started'): print(f'{case:16s} ABORTED (SNES failures) at output {h["nt"]-1}: not a result'); continue
    flag = '  <-- ENERGY NOT CONSERVED' if h['closure']>1.05 else ''
    print(f"{case:16s} Ti_u {h['Tiu']:6.1f}/{l['Tiu']:6.1f} Ti_t {h['Ti_t']:5.1f}/{l['Tit']:5.1f} out={h['nt']-1:3d}{'*' if done else ' '} dTt/out={h['dTt']:.1e} | Tu {h['Tu']:6.1f}/{l['Tu']:6.1f}  Tt {h['Tt']:6.2f}/{l['Tt']:6.2f}  nt {h['ntgt']/1e19:6.3f}/{l['ntgt']/1e19:6.2f}  flux {h['flux']/1e23:6.3f}/{l['flux']/1e23:6.2f}  front {h['front']:5.1f}/{l['front']:5.1f}  (Hermes/Leg1D, nu={h['nu']/1e19:.2f})")
