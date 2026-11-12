import sys, json, scipy.io as sio, numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=220)
src=sys.argv[1]  # usage: python3 mastu_geometry_trace.py SOLPS_shape_scan.mat UNUSED out.json
m=sio.loadmat(src)
res={}
for c in ['CD','ED','SXD']:
  p=m['output_'+c]['params'][0,0]; g=lambda k: p[k][0,0]
  cr,cz,crG,czG,Bp,vol=g('cr'),g('cz'),g('crG'),g('czG'),g('Bp'),g('vol')
  nx=cr.shape[0]; omp=int(g('omp')[0,0]); jsep=int(g('sep')[0,0]); x4=int(g('xcut').ravel()[4])
  # poloidal cell length via face midpoints: -x face = corners 0,2 ; +x face = corners 1,3
  fm=lambda ix,j,a,b: np.array([(crG[ix,j,a]+crG[ix,j,b])/2,(czG[ix,j,a]+czG[ix,j,b])/2])
  hx=np.array([[np.linalg.norm(fm(i,j,1,3)-fm(i,j,0,2)) for j in range(cr.shape[1])] for i in range(nx)])
  if c=='CD': print('hx last 4 cells ring 20:',hx[-4:,jsep+1], 'vol', vol[-4:,jsep+1])
  rings={}
  for j in range(jsep+1, jsep+9):
    last = nx-1 if hx[nx-1,j]>1e-9 else nx-2   # drop zero-length guard cell
    ixs=np.arange(omp,last+1)
    Bpol=np.abs(Bp[ixs,j,0]); Btot=Bp[ixs,j,3]; Bphi=np.abs(Bp[ixs,j,2])
    pitch=Btot/Bpol
    # nodes: OMP cell centre, then for each cell: +x face (and following centre)
    R=[cr[omp,j]]; Z=[cz[omp,j]]; Bn=[Btot[0]]; Bpn=[Bpol[0]]; Bt=[Bphi[0]]; spol=[0.]; spar=[0.]
    isx=None
    for k,i in enumerate(ixs):
      # half cell to +x face
      f=fm(i,j,1,3); cc=np.array([cr[i,j],cz[i,j]])
      d1=np.linalg.norm(f-cc)
      if k+1<len(ixs):
        Bf=0.5*(Btot[k]+Btot[k+1]); Bpf=0.5*(Bpol[k]+Bpol[k+1]); Bphf=0.5*(Bphi[k]+Bphi[k+1])
      else:  # target face: extrapolate linearly from last two cells
        Bf=Btot[k]+0.5*(Btot[k]-Btot[k-1]); Bpf=Bpol[k]+0.5*(Bpol[k]-Bpol[k-1]); Bphf=Bphi[k]+0.5*(Bphi[k]-Bphi[k-1])
      spol.append(spol[-1]+d1); spar.append(spar[-1]+d1*0.5*(pitch[k]+Bf/Bpf))
      R.append(f[0]); Z.append(f[1]); Bn.append(Bf); Bpn.append(Bpf); Bt.append(Bphf)
      if i==x4-1: isx=len(R)-1   # face between x4-1 and x4 = X-point face
      if k+1<len(ixs):
        cn=np.array([cr[ixs[k+1],j],cz[ixs[k+1],j]]); d2=np.linalg.norm(cn-f)
        spol.append(spol[-1]+d2); spar.append(spar[-1]+d2*0.5*(Bf/Bpf+pitch[k+1]))
        R.append(cn[0]); Z.append(cn[1]); Bn.append(Btot[k+1]); Bpn.append(Bpol[k+1]); Bt.append(Bphi[k+1])
    R,Z,Bn,Bpn,Bt,spol,spar=map(np.array,(R,Z,Bn,Bpn,Bt,spol,spar))
    L=spar[-1]; sx=spar[isx]
    # separatrix (face between ring jsep and jsep+1) at OMP: corners 0,1 of ring jsep+1 cell (lower radial face) -- R at Z of OMP centre
    Rsep_omp=0.5*(crG[omp,jsep+1,0]+crG[omp,jsep+1,1]); dr=cr[omp,j]-Rsep_omp
    Xpt=[float(crG[x4,jsep+1,0]),float(czG[x4,jsep+1,0])]
    # DLS Eq.2 (Verhaegh 2024 Methods): xi from target, dxi = (Bx/B) ds ; Ct ∝ Bt/Bx^(3/7) * (∫_t^x B^2 dxi + ∫_x^u B^2 (L-xi)/(L-xi_x) dxi)^(-2/7)
    s_t=L-spar[::-1]; B_t=Bn[::-1]; Bx=Bn[isx]
    dxi=np.diff(s_t)*0.5*(Bx/B_t[1:]+Bx/B_t[:-1]); xi=np.r_[0,np.cumsum(dxi)]
    ix_t=len(R)-1-isx; Lxi=xi[-1]; xix=xi[ix_t]
    f=B_t**2*np.where(np.arange(len(xi))<=ix_t,1.0,(Lxi-xi)/(Lxi-xix))
    I=np.sum(0.5*(f[1:]+f[:-1])*dxi)
    Ct=B_t[0]/Bx**(3/7)*I**(-2/7)
    rings[j]=dict(R=R,Z=Z,B=Bn,Bpol=Bpn,Bphi=Bt,s_pol=spol,s_par=spar,isx=isx,L=L,sx=sx,dr=dr,Xpt=Xpt,Ct=Ct,Rsep=Rsep_omp)
    if j<0: print(f"{c} ring {j}: dr_omp={dr*1e3:.3f} mm  L_par={L:.2f} m  L_par(X->t)={L-sx:.2f} m  L_pol(X->t)={spol[-1]-spol[isx]:.3f} m  L_pol(omp->t)={spol[-1]:.3f}  "
          f"Bx={Bn[isx]:.3f} Bt={Bn[-1]:.3f} Bx/Bt={Bn[isx]/Bn[-1]:.3f}  B_omp={Bn[0]:.3f} Rt={R[-1]:.3f} Zt={Z[-1]:.3f} Xpt={np.round(Xpt,3)} Rsep_omp={Rsep_omp:.4f} Ct(a.u.)={Ct:.4f}")
  res[c]=rings
for c,rings in res.items():
  print(c, 'j dr_mm L L_xt Bx/Bt Ct')
  for j,r in rings.items(): print('  ',j, round(r['dr']*1e3,3), round(r['L'],2), round(r['L']-r['sx'],2), round(r['B'][r['isx']]/r['B'][-1],3), round(r['Ct'],4), 'Rt',round(r['R'][-1],3))
import json, datetime
r5=lambda a: [float(f"{x:.6g}") for x in np.asarray(a)]
shots={'SXD':(46860,'Super-X'),'ED':(47079,'Elongated'),'CD':(46866,'Conventional')}
tab1={'SXD':dict(Rt=1.45,Fx=9,FR=2.3,L=19,Lpol=1.3),'ED':dict(Rt=1.11,Fx=6,FR=1.7,L=17,Lpol=1.1),'CD':dict(Rt=0.79,Fx=3.3,FR=1.2,L=13,Lpol=0.64)}
dls={'CD':0.45206783980746545,'ED':0.28799301495426166,'SXD':0.21569086382892577}
J={"_meta":{
 "created":"2026-11-11",
 "dataset":"Verhaegh et al., Divertor shaping with neutral baffling..., arXiv 2311.08586; UKAEA open data doi:10.14468/9m0q-kc26 (mu02_CD_ED_SXD_data.zip, 1.03 GB, single archive, no per-file download; members fetched by HTTP range reads of the zip)",
 "source_file":"src/verhaegh_geom/mu02_CD_ED_SXD_data/SOLPS synthetic diagnostic/SOLPS_shape_scan.mat",
 "what_it_is":"SOLPS-ITER B2.5 grids (connected double null, 38 radial rings incl. guards, 146 (CD) / 186 (ED,SXD) poloidal cells) for the CD/ED/SXD shape scan. Paper Methods 4.4: built 'using corresponding experimental magnetic equilibria for the Super-X, Elongated and Conventional divertors'. The exact EFIT++ shot/time behind each grid is NOT recorded in the file. No gEQDSK / EFIT psi(R,Z) exists anywhere in the dataset.",
 "method":"Field-line geometry along a B2 flux ring (cell-centre/face-midpoint polyline from the outboard-midplane cell, ix=omp, to the lower-outer target face). ds_par = ds_pol*|B|/|B_pol| using the B2 bb vector (params.Bp[...,0]=B_pol, [...,2]=B_phi, [...,3]=|B|; B_phi*R = 0.525 T m const). Face values = mean of neighbouring cells, target face linearly extrapolated. X-point = corner shared by last core ring and first SOL ring at the lower-outer cut (xcut[4]). Ring 20 (0-based) is the first SOL ring (verified: its cells connect across both X-point cuts; ring 19 does not). params.B (~2.37x |B|) is unidentified and NOT used.",
 "s_convention":"s_par, s_pol measured from the outboard midplane cell centre (s=0) toward the lower outer target (s=L_par). Arrays sampled at alternating cell centres and poloidal faces (native grid, no resampling).",
 "checks":"Ring 21 (0.35-0.51 mm outside sep at OMP, the paper applies DLS 0.5 mm out) reproduces Table 1 R_t, F_R=B_x/B_t and L_pol(X->t) within 2-6 %; DLS Eq.2 C_t ratios from these profiles SXD/CD=0.487, ED/CD=0.642 vs dataset DLS_data.npz 0.477, 0.637. L_par(OMP->t) is 16-21 m here vs Table 1 13/17/19 m: in this near-connected double null L_par diverges logarithmically at the separatrix; Table 1 values correspond to ~1.5-2.5 mm outside the separatrix on these grids (see ring_scan).",
 "units":"m, T"}}
for c in ['SXD','ED','CD']:
  rings=res[c]; prim=rings[21]
  def prof(r):
    isx=r['isx']; return {
     "dr_sep_omp_m":float(f"{r['dr']:.4g}"),
     "s_par_m":r5(r['s_par']),"s_pol_m":r5(r['s_pol']),"B_tot_T":r5(r['B']),"B_pol_T":r5(r['Bpol']),"B_phi_T":r5(r['Bphi']),"R_m":r5(r['R']),"Z_m":r5(r['Z']),
     "xpoint_index":int(isx),"s_par_xpoint_m":float(f"{r['sx']:.5g}"),
     "L_par_total_m":float(f"{r['L']:.4g}"),"L_par_xpt_to_target_m":float(f"{r['L']-r['sx']:.4g}"),
     "L_pol_total_m":float(f"{r['s_pol'][-1]:.4g}"),"L_pol_xpt_to_target_m":float(f"{r['s_pol'][-1]-r['s_pol'][isx]:.4g}"),
     "B_xpt_T":float(f"{r['B'][isx]:.4g}"),"B_target_T":float(f"{r['B'][-1]:.4g}"),"B_omp_T":float(f"{r['B'][0]:.4g}"),
     "Bx_over_Bt":float(f"{r['B'][isx]/r['B'][-1]:.4g}"),"R_target_m":float(f"{r['R'][-1]:.4g}"),"Z_target_m":float(f"{r['Z'][-1]:.4g}"),
     "Ct_DLS_eq2_au":float(f"{r['Ct']:.4g}")}
  J[c]={"shot":shots[c][0],"configuration":shots[c][1]+" Divertor ("+c+")",
   "time_s":None,
   "time_note":"Paper Fig.1 shows these shots at t=0.45 s; the SOLPS grid's source equilibrium time is not recorded."+(" CD: experimental table shot is 46866 but the dataset's CD spectroscopy/Thomson files are shot 46762; which CD equilibrium the SOLPS grid used is unknown." if c=='CD' else ""),
   "source_file":J["_meta"]["source_file"]+f" :: output_{c}.params",
   "provenance":"SOLPS-ITER grid built from an experimental MAST-U "+c+" equilibrium (EFIT++), not necessarily this exact shot/time; geometry traced by own numpy script, no dataset code run, no pickle loaded.",
   "xpoint_RZ_m":[round(v,4) for v in prim['Xpt']],
   "Rsep_omp_solps_m":round(prim['Rsep'],4),
   "table1_paper":tab1[c],"dls_Ct_dataset_au":dls[c],
   "flux_tube_primary_ring21":prof(prim),
   "flux_tube_first_sol_ring20":prof(rings[20]),
   "flux_tubes_all":{str(j):prof(r) for j,r in rings.items()},
   "ring_scan":[{"ring":j,"dr_sep_omp_mm":round(r['dr']*1e3,3),"L_par_m":round(r['L'],3),"L_par_xpt_to_target_m":round(r['L']-r['sx'],3),
                 "L_pol_xpt_to_target_m":round(r['s_pol'][-1]-r['s_pol'][r['isx']],3),"Bx_over_Bt":round(r['B'][r['isx']]/r['B'][-1],4),
                 "B_xpt_T":round(r['B'][r['isx']],4),"B_target_T":round(r['B'][-1],4),"R_target_m":round(r['R'][-1],4),"Ct_DLS_eq2_au":round(r['Ct'],4)} for j,r in rings.items()]}
J["_meta"]["thomson_Rsep_omp_check"]="EFIT psi_n at TS points (src/verhaegh_geom/.../Thomson/TS_*.mat) gives R_sep(OMP, t~0.45 s) = 1.385 (46860), 1.382 (47079), 1.377 (46762) m vs SOLPS grids 1.378/1.378/1.3755 m"
json.dump(J,open(sys.argv[3],'w'),indent=1)
print('wrote',sys.argv[3])
