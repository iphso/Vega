import sys, os, json, collections, numpy as np, scipy.io as sio
"""Rebuild mastu_wall.json (run from outside the data dir:  python3 -E mastu_wall_extract.py <workdir>).
Step 1: EIRENE triangle-mesh boundary loops from SOLPS_shape_scan.mat (scipy.io.loadmat; data only).
Step 2: collinear-node removal -> wall.npy.  Step 3: FreeGSNKE pickles read via pickletools opcodes (never unpickled).
Step 4: assemble mastu_wall.json (hand-labelled segments are copied from the extracted vertices).
"""
import os, sys
HERE=os.path.dirname(os.path.abspath(__file__)); WORK=sys.argv[1] if len(sys.argv)>1 else '.'
os.chdir(WORK)
MAT=os.path.join(HERE,'src/verhaegh_geom/mu02_CD_ED_SXD_data/SOLPS synthetic diagnostic/SOLPS_shape_scan.mat')
SRC=os.path.join(HERE,'src/mastu_wall')
# ---- step 1
d=sio.loadmat(MAT,squeeze_me=True,struct_as_record=False)
out={}
for case in ['CD','ED','SXD']:
    p=getattr(d['output_'+case],'params')
    R=p.Eirene_tr; Z=p.Eirene_tz
    print(case, 'R',R.min(),R.max(),'Z',Z.min(),Z.max())
    pts=np.round(np.stack([R.ravel(),Z.ravel()],1),6)
    uniq,inv=np.unique(pts,axis=0,return_inverse=True)
    tri=inv.reshape(-1,3)
    cnt=collections.Counter()
    for t in tri:
        for a,b in ((t[0],t[1]),(t[1],t[2]),(t[2],t[0])):
            cnt[tuple(sorted((a,b)))]+=1
    bed=[e for e,c in cnt.items() if c==1]
    print(' nodes',len(uniq),'boundary edges',len(bed), 'cnt>2',sum(c>2 for c in cnt.values()))
    adj=collections.defaultdict(list)
    for a,b in bed: adj[a].append(b); adj[b].append(a)
    print(' degree hist',collections.Counter(len(v) for v in adj.values()))
    seen=set(); loops=[]
    for s in adj:
        if s in seen: continue
        loop=[s]; seen.add(s); prev=None; cur=s
        while True:
            nx=[n for n in adj[cur] if n!=prev and n not in seen]
            if not nx: break
            prev,cur=cur,nx[0]; seen.add(cur); loop.append(cur)
        loops.append(loop)
    loops.sort(key=len,reverse=True)
    for L in loops:
        xy=uniq[L]; x,y=xy[:,0],xy[:,1]
        area=0.5*np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y)
        print('  loop',len(L),'area',round(area,4),'R',x.min().round(3),x.max().round(3),'Z',y.min().round(3),y.max().round(3))
    out[case]=[uniq[L].tolist() for L in loops]
    print(' baratron R',p.__dict__.keys() if False else '', d['output_'+case].Baratron.Orientation.Rp, d['output_'+case].Baratron.Orientation.Zp, d['output_'+case].Baratron.Orientation.Lp,d['output_'+case].Baratron.Orientation.Dp,d['output_'+case].Baratron.Orientation.ap, d['output_'+case].Baratron.Pressure.P)
json.dump(out,open('loops.json','w'))
# ---- step 2
L=json.load(open('loops.json'))
def simp(xy,tol=1e-4):
    xy=np.array(xy)
    # orient CCW
    x,y=xy[:,0],xy[:,1]
    if 0.5*np.sum(x*np.roll(y,-1)-np.roll(x,-1)*y)<0: xy=xy[::-1]
    # start at outboard midplane-ish: max R with Z closest 0
    i0=np.argmin(np.abs(xy[:,1])-xy[:,0]*10); xy=np.roll(xy,-i0,0)
    keep=[]
    n=len(xy)
    for i in range(n):
        a,b,c=xy[i-1],xy[i],xy[(i+1)%n]
        cr=abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))/max(np.hypot(*(c-a)),1e-12)
        if cr>tol: keep.append(i)
    return xy[keep]
S={k:simp(v[0]) for k,v in L.items()}
for k,v in S.items(): print(k,len(v))
# compare walls
def key(a): return set(map(tuple,np.round(a,4)))
print('CD==ED',key(S['CD'])==key(S['ED']),'CD==SXD',key(S['CD'])==key(S['SXD']))
print(len(key(S['CD'])^key(S['SXD'])), sorted(key(S['CD'])^key(S['SXD']))[:20])
np.save('wall.npy',S['CD'])

# ---- step 3
import pickletools
def read_pk(path,outp):
    data=open(path,'rb').read(); ops=[(op.name,arg) for op,arg,pos in pickletools.genops(data)]
    assert not {'GLOBAL','STACK_GLOBAL','REDUCE','BUILD','INST','OBJ','NEWOBJ'} & {o for o,_ in ops}
    fl=[a for o,a in ops if o=='BINFLOAT']; json.dump([[fl[i],fl[i+1]] for i in range(0,len(fl),2)],open(outp,'w'))
read_pk(os.path.join(SRC,'freegsnke_MAST-U_like_wall.pickle'),'fnke_wall.json')
# ---- step 4
w=np.load('wall.npy')  # CCW, starts at (2.0,1.007)
r=lambda a:[[round(float(x),4),round(float(y),4)] for x,y in a]
wall=r(w)+[r(w)[0]]
def seg(pts): return r(np.array(pts))
fn=json.load(open('fnke_wall.json'))
fs_r=[1.6,1.2503,1.3483,1.47,1.47,1.45,1.45,1.3214,1.1904,0.89296,0.86938,0.83981,0.82229,0.81974,0.81974,0.82734,0.8548,0.89017,0.91974,0.94066,1.555,1.85,2,2,2,2,1.3188,1.7689,1.7301,1.35,1.09,1.09,0.90576,0.87889,0.87889,0.90717,0.53948,0.5112,0.50553,0.53594,0.5074,0.4974,0.5074,0.4788,0.4688,0.4788,0.333,0.333,0.275,0.334,0.261,0.261,0.244,0.261,0.261,0.244,0.261,0.261]
fs_z=[1,1,0.86,0.86,0.81,0.81,0.82,0.82,1.007,1.304,1.3312,1.3826,1.4451,1.4812,1.4936,1.5318,1.5696,1.5891,1.5936,1.5936,1.567,1.08,1.08,1.7,2.035,2.169,2.169,1.7189,1.68,2.06,2.06,2.06,1.8786,1.9055,1.9055,1.8772,1.5095,1.5378,1.5321,1.5017,1.4738,1.4838,1.4738,1.4458,1.4558,1.4458,1.303,1.1,1.1,1.1,0.502,0.348,0.348,0.348,0.146,0.146,0.146,0]
fs_R=fs_r+fs_r[::-1]; fs_Z=fs_z+[-z for z in fs_z[::-1]]
lower=w[w[:,1]<-0.99]
nose_idx=[i for i,p in enumerate(w) if p[1]<-1.0 and 0.8<p[0]<1.2]
out={
"sources":[
 {"id":"SOLPS_EIRENE","what":"Outer boundary of the EIRENE triangle mesh (params.Eirene_tr/Eirene_tz) for the CD, ED and SXD SOLPS-ITER cases in SOLPS_shape_scan.mat (Verhaegh et al. data release accompanying arXiv 2311.08586)","path":"exhaust/validation/data/src/verhaegh_geom/mu02_CD_ED_SXD_data/SOLPS synthetic diagnostic/SOLPS_shape_scan.mat","license":"as per the Verhaegh et al. data release (already in repo; see that source's terms)","role":"PRIMARY: wall, lower_divertor.*"},
 {"id":"FreeGS_MASTU","what":"MAST-U limiter polygon in freegs.machine.MASTU() / MASTU_simple() (identical rwall/zwall, up-down mirrored)","url":"https://github.com/freegs-plasma/freegs/blob/master/freegs/machine.py","local":"exhaust/validation/data/src/mastu_wall/freegs_machine.py","license":"LGPL-3.0 (freegs_LICENSE)","role":"cross-check + tile-gap notches"},
 {"id":"FreeGSNKE_MASTU_like","what":"machine_configs/MAST-U/MAST-U_like_wall.pickle and _limiter.pickle ('MAST-U-like', source UKAEA). Read via pickletools opcode disassembly only (verified: no GLOBAL/REDUCE/BUILD opcodes; list of {R,Z} float dicts); never unpickled","url":"https://github.com/FusionComputingLab/freegsnke/tree/main/machine_configs/MAST-U","local":"exhaust/validation/data/src/mastu_wall/freegsnke_MAST-U_like_wall.pickle","license":"LGPL-3.0 (freegsnke_LICENSE)","role":"cross-check of plasma-facing divertor surfaces; tile gaps"},
 {"id":"Havlickova2015","what":"E. Havlickova et al., PPCF 57 (2015) 115001, 'SOLPS analysis of the MAST-U divertor with the effect of heating power and pumping...' (CCFE-PR(15)52), Fig. 7: cryopump position marker in the SOLPS model","url":"https://scientific-publications.ukaea.uk/wp-content/uploads/Preprints/CCFE-PR1552.pdf","local":"exhaust/validation/data/src/mastu_wall/CCFE-PR1552.pdf","license":"UKAEA preprint, free to view; UKAEA copyright holder (reproduction enquiries to UKAEA Publications Officer)","role":"pump location (digitised)"}
],
"units":"metres; (R,Z); Z=0 at midplane; machine treated as up-down symmetric",
"wall": wall,
"wall_orientation":"counter-clockwise in (R,Z), closed (first point repeated). Starts at outboard vessel wall R=2.0, Z=+1.007, goes over the upper baffle/divertor, down the centre column, through the lower divertor and back up R=2.0. This is the EIRENE neutral-domain boundary (vacuum-vessel side), NOT the plasma-facing limiter: the main-chamber outer boundary is the vessel at R=2.0 m.",
"core_hole_note":"The EIRENE mesh also has an inner boundary (B2 core boundary, ~60 nodes, R 0.43-1.33) that is not a wall; omitted.",
"lower_divertor":{
 "baffle":{
   "description":"Solid lower baffle block ('nose' + divertor-chamber roof) separating the main chamber from the lower divertor chamber; in the SOLPS/EIRENE model it is gas-tight - the only main-chamber<->divertor connection is the divertor throat between the nose and the inclined inner wall (min. gap 0.183 m, nose point (0.84,-1.551) to the T1-T3 line). Polyline from the main-chamber side, around the nose, along the roof to the vessel wall.",
   "polyline": seg([[2.0,-1.007],[1.191,-1.007],[0.893,-1.304],[0.868,-1.334],[0.847,-1.368],[0.832,-1.404],[0.823,-1.442],[0.82,-1.481],[0.82,-1.49],[0.825,-1.522],[0.84,-1.551],[0.864,-1.573],[0.893,-1.587],[0.925,-1.59],[1.69,-1.552],[2.0,-1.56]]),
   "nose_tip_minR":[0.82,-1.485],
   "solid_block_closed_polygon": seg([[2.0,-1.007],[1.191,-1.007],[0.893,-1.304],[0.868,-1.334],[0.847,-1.368],[0.832,-1.404],[0.823,-1.442],[0.82,-1.481],[0.82,-1.49],[0.825,-1.522],[0.84,-1.551],[0.864,-1.573],[0.893,-1.587],[0.925,-1.59],[1.69,-1.552],[2.0,-1.56],[2.0,-1.007]])
 },
 "chamber":{
   "description":"Lower divertor chamber + sub-divertor (pump plenum) as a closed polygon, cut from the main chamber at the divertor entrance: the cut is taken roughly horizontally at Z=-1.30 from the centre column (0.333,-1.30) to the nose (0.893,-1.304). Includes the plenum behind T5 (between the T5 plate and the R=2.0 vessel wall), connected to the divertor chamber only over the top of T5 (tip (1.73,-1.68) to roof ~0.13 m gap; tip to R=2.0 wall 0.23-0.27 m).",
   "polygon_ccw": seg([[0.333,-1.2987],[0.3364,-1.3064],[1.09,-2.06],[1.35,-2.06],[1.73,-1.68],[1.769,-1.719],[1.319,-2.169],[2.0,-2.169],[2.0,-1.56],[1.69,-1.552],[0.925,-1.59],[0.893,-1.587],[0.864,-1.573],[0.84,-1.551],[0.825,-1.522],[0.82,-1.49],[0.82,-1.481],[0.823,-1.442],[0.832,-1.404],[0.847,-1.368],[0.868,-1.334],[0.893,-1.304],[0.333,-1.2987]]),
   "T5_plate_closed_polygon": seg([[1.35,-2.06],[1.73,-1.68],[1.769,-1.719],[1.319,-2.169],[1.35,-2.06]]),
   "T5_plate_note":"T5 is a thin (~0.055 m) inclined plate; plasma side (1.35,-2.06)->(1.73,-1.68), back side (1.769,-1.719)->(1.319,-2.169). The small closing edge at the bottom is approximate (EIRENE mesh: the floor at Z=-2.06 meets T5 at R=1.35 and the plenum floor is Z=-2.169).",
   "sub_divertor_plenum_approx": seg([[1.319,-2.169],[2.0,-2.169],[2.0,-1.56],[1.769,-1.719]])
 },
 "targets":{
   "note":"Plasma-facing target surfaces from the EIRENE wall; tile boundaries along the inclined wall from tile-gap notches in the FreeGSNKE/FreeGS walls (gaps at R~0.536,Z~-1.512 and R~0.905,Z~-1.885). T-numbering inferred from MAST-U convention (T4 = flat floor, T5 = Super-X inclined target) and consistent with SOLPS strike points: CD outer strike (0.791,-1.760) on T2, ED (1.112,-2.059) on T4, SXD (1.439,-1.970) on T5. Moderate confidence on T1/T2/T3 split (some papers place CD strike on T3).",
   "centre_column_lower":{"polyline":seg([[0.333,-1.1],[0.333,-1.2987],[0.3364,-1.3064]])},
   "T1":{"polyline":seg([[0.3364,-1.3064],[0.537,-1.507]]),"confidence":"tile ends approx +-0.01 m"},
   "T2":{"polyline":seg([[0.537,-1.507],[0.905,-1.875]])},
   "T3":{"polyline":seg([[0.905,-1.875],[1.09,-2.06]])},
   "T4":{"polyline":seg([[1.09,-2.06],[1.35,-2.06]]),"note":"flat floor"},
   "T5":{"polyline":seg([[1.35,-2.06],[1.73,-1.68]]),"note":"inclined Super-X target; plate tip at (1.73,-1.68)-(1.769,-1.719)"},
   "strike_points_SOLPS":{"CD":[0.791,-1.760],"ED":[1.112,-2.059],"SXD":[1.439,-1.970]}
 },
 "pump":{
   "cryopump_marker":{"R":1.67,"Z":-1.93,"reading_error_m":0.02,"source":"digitised from Havlickova et al. 2015 Fig. 7 (SOLPS model pump marker, in the sub-divertor plenum behind T5); marker is symbolic, not a surface"},
   "pumping_speeds_reported":{"Havlickova2015_MAST_U_design_runs":"42 m^3/s (cryopump)","Xia_FEC2025_SOLPS":"lower sub-divertor cryopump 50 m^3/s on/off, wall+turbo 10.7 m^3/s"},
   "campaign_caveat":"Per Xia et al. (IAEA FEC 2025, UKAEA) the lower-divertor cryopump was first used in MU04; the Verhaegh shots (46762, 46860, 47079; MU02/MU03) predate it -> pumping then was turbo + wall only. Not independently verified.",
   "baratron_gauges_in_SOLPS_file":{"positions":[[1.9,-2.0],[1.9,0.0]],"orientation_rad":-1.5708,"aperture_D_m":0.05,"note":"sub-divertor gauge at (1.9,-2.0) sits in the plenum behind T5; second at outboard midplane vessel wall. Synthetic pressures stored in params as atom-equivalent densities (P field)."}
 }
},
"crosscheck":{
 "case_consistency":"CD/ED/SXD EIRENE walls agree to <=7.6 mm (differences only at the T4/T5 corner, a mesh-node chamfer).",
 "vs_FreeGSNKE_wall":"Divertor + baffle surfaces agree with the FreeGSNKE MAST-U-like plasma-facing wall to <=1.1 cm; main chamber differs (FreeGSNKE has in-vessel limiter/coil armour at R=1.28-1.8; EIRENE domain goes to the vessel at R=2.0).",
 "freegsnke_wall_MAST_U_like": fn,
 "freegs_mastu_limiter":{"R":fs_R,"Z":fs_Z}
},
"provenance":"wall + lower_divertor extracted from the EIRENE triangle mesh in Verhaegh et al.'s SOLPS-ITER shape-scan file: unique boundary edges of the triangle union (edges used by exactly one triangle), chained into loops (outer 793 nodes = vessel, inner 60 = B2 core boundary), then collinear nodes removed (1e-4 m tolerance) -> 52 vertices. Up-down symmetric to 1e-4 m. Coordinates are machine-readable (no digitisation) except the pump marker.",
"notes":"This is the neutral domain EIRENE actually used for the Verhaegh SOLPS runs, so a 2-D neutral diffusion model on it is consistent with those simulations. Captured: tightly baffled lower divertor chamber, gas-tight baffle block (nose + roof) separating it from the main chamber, the throat, T1-T5 surfaces, and the sub-divertor plenum behind T5 where the pump/baratron sit. Not captured: real leakage paths through the baffle (tile gaps, coil-case gaps, port penetrations) - the SOLPS model assumes leakage only through the throat; divertor coil cases as separate obstacles; toroidal non-uniformity (tile shaping, ports); the actual cryopump surface (only a marker). Simplified relative to CAD."
}
json.dump(out,open(os.path.join(HERE,'mastu_wall.json'),'w'),indent=1)
print('ok')
# sanity: chamber polygon area & baratron inside
from matplotlib.path import Path
ch=np.array(out['lower_divertor']['chamber']['polygon_ccw']); print('chamber area',0.5*abs(np.sum(ch[:,0]*np.roll(ch[:,1],-1)-np.roll(ch[:,0],-1)*ch[:,1])))
print('baratron in chamber',Path(ch).contains_point((1.9,-2.0)),'pump',Path(ch).contains_point((1.67,-1.93)))
print('wall contains',Path(np.array(wall)).contains_point((1.67,-1.93)))
# ---- step 5: annotations added after cross-checking against the FreeGS limiter and plotting
p=os.path.join(HERE,'mastu_wall.json'); J=json.load(open(p))
J['crosscheck']['vs_FreeGS_limiter']="FreeGS MASTU() limiter matches the EIRENE wall at the nose, T1-T5, T5 plate and plenum floor (shared vertices e.g. (1.09,2.06),(1.35,2.06),(1.7301,1.68),(1.7689,1.7189),(1.3188,2.169)), but behind the baffle it runs roof(1.555,-1.567)->(1.85,-1.08)->(2.0,-1.08), i.e. it treats the volume R~1.6-2.0, Z -1.08..-1.56 as open to the divertor/plenum side, whereas EIRENE closes it at the roof (Z~-1.55). Real-machine content of that volume (divertor coil cases / ducting) is not resolved by these public sources."
J['notes']+=" Diagnostic plot: mastu_wall.png."
json.dump(J,open(p,'w'),indent=1)
