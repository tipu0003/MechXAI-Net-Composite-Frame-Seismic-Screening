"""New, fully specified parametric FE study; does NOT recreate unavailable original inputs.

All quantities, loading and sections are declared explicitly and audited.
Research models are idealized linear elastic frame models under equivalent static forces.
The steel-level codes 2/4/6/8 represent CES steel area (%) or CFST t=12/14/16/18mm,
NOT an impossible uniform steel area percentage for a 12mm CFST tube.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,math
from pathlib import Path
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1]
GRID=ROOT/"02_models"/"design_grid_5016.csv"
DEST=ROOT/"02_models"/"full_fe_inputs"
MASS_AREA_SLAB=0.15
FLOOR_SIDL=2.0
FLOOR_LL=3.0
FLOOR_LIVE_FOR_SEISMIC=0.25
Y_STOREY=3.0
BAY_X,BAY_Z=5.0,6.0
N_X,N_Z=5,6
DENS_CONC,DENS_STEEL=25.0,78.5 # kN/m3
ES=200_000_000.0 # kN/m2
Z,I,R=0.36,1.0,5.0
STEEL_THICKNESS={2:0.012,4:0.014,6:0.016,8:0.018}
PRICE_CONC=8600
PRICE_REBAR=75
PRICE_STRUCT_STEEL={250:95,350:100}
CO2_CONC=315
CO2_REBAR=1.8
CO2_STEEL=2.1
CONC_GRADE=(30,40,50)
G=9.80665

def node(k,i,j): return k*N_X*N_Z+i*N_Z+j+1
def square_inertia(a):return a**4/12
def section(fck,system,rho_pct,fy):
    e_c=5000*math.sqrt(fck)*1000  # MPa to kN/m2
    ratio=ES/e_c
    if system=="RC":
        b=0.55; area=b*b; inertia=square_inertia(b)
        # Equivalent stiffness of RC used at full-section elastic stiffness.
        return dict(ax=area,iy=inertia,iz=inertia,ix=2*inertia,
                    weight_per_m=(area*DENS_CONC),concrete_area=area,
                    structural_area=0,rebar_area=0.015*area,
                    ec=e_c,description="gross uncracked RC")
    if system=="CES":
        b=0.55;h=0.44;bf=0.30
        a_g=b*b
        as_target=a_g*rho_pct/100
        # Steel I: two flanges bf x tf and web tw=0.6 tf x clear web height.
        # Solve -1.2 tf^2 +(2bf+0.6h)tf-as_target=0.
        B=2*bf+0.6*h
        tf=(B-math.sqrt(B*B-4*1.2*as_target))/(2*1.2)
        tw=0.6*tf
        a_s=2*bf*tf+tw*(h-2*tf)
        # steel strong axis inertia about horizontal centroidal line (local z)
        izs=2*(bf*tf**3/12 + bf*tf*(h/2-tf/2)**2)+tw*(h-2*tf)**3/12
        iys=2*(tf*bf**3/12)+(h-2*tf)*tw**3/12
        area_eq=a_g+(ratio-1)*a_s
        i0=square_inertia(b)
        iy=i0+(ratio-1)*iys
        iz=i0+(ratio-1)*izs
        return dict(ax=area_eq,iy=iy,iz=iz,ix=2*math.sqrt(iy*iz),
                    weight_per_m=(a_g-a_s)*DENS_CONC+a_s*DENS_STEEL,
                    concrete_area=a_g-a_s,structural_area=a_s,
                    rebar_area=0,ec=e_c,description="idealized central I-core",
                    ces_tf_m=tf,ces_tw_m=tw,ces_bf_m=bf,ces_h_m=h)
    if system=="CFST":
        b=0.45;t=STEEL_THICKNESS[rho_pct];inner=b-2*t
        a_tube=b*b-inner*inner
        a_c=inner*inner
        i_s=(b**4-inner**4)/12
        i_c=inner**4/12
        return dict(ax=a_c+ratio*a_tube,iy=i_c+ratio*i_s,
                    iz=i_c+ratio*i_s,ix=2*(i_c+ratio*i_s),
                    weight_per_m=a_c*DENS_CONC+a_tube*DENS_STEEL,
                    concrete_area=a_c,structural_area=a_tube,rebar_area=0,
                    ec=e_c,description="square concrete filled steel tube",
                    thickness_m=t,steel_area_fraction=a_tube/(b*b))
    raise ValueError(system)

def placement_mask(storeys,scheme,repl):
    coords=[(s,i,j) for s in range(1,storeys+1) for i in range(N_X) for j in range(N_Z)]
    total=len(coords); target=round(total*repl/100)
    assert total*repl%100==0
    if scheme=="FF":
        return set(coords)
    if scheme=="NONE":
        return set()
    corners=((0,0),(0,N_Z-1),(N_X-1,0),(N_X-1,N_Z-1))
    def corner_dist(i,j):
        return min(abs(i-ci)+abs(j-cj) for ci,cj in corners)
    def edge_dist(i,j):
        return min(i,N_X-1-i,j,N_Z-1-j)
    # Sort keys are all deterministic and distinct across placement patterns.
    def key(c):
        s,i,j=c
        mix=(i*37+j*13+s*7)%31
        if scheme=="LS": return (s,edge_dist(i,j),mix,i,j)
        if scheme=="CC": return (corner_dist(i,j),s,mix,i,j)
        if scheme=="EF": return (min(i,N_X-1-i),s,(j*7+s*5)%23,j,i)
        if scheme=="FFP": return (edge_dist(i,j),(s*7+i*3+j*5)%23,s,j,i)
        raise ValueError(scheme)
    return set(sorted(coords,key=key)[:target])

def spectrum(soil,T):
    if T<=0.1:return 1+15*T
    thresh,k=(0.55,1.36) if soil=="SM" else (0.67,1.67)
    if T<=thresh:return 2.5
    if T<=4:return k/T
    raise ValueError("outside model's code-spectrum range")

def section_line(members,prop):
    if not members:return []
    groups=[]
    ids=sorted(set(members))
    i=0
    while i<len(ids):
        start=ids[i];end=start;i+=1
        while i<len(ids) and ids[i]==end+1:
            end=ids[i];i+=1
        groups.append(str(start) if start==end else f"{start} TO {end}")
    out=[]
    current=""
    props="PRIS AX {ax:.6g} IY {iy:.8g} IZ {iz:.8g} IX {ix:.8g}".format(**prop)
    for g in groups:
        if len(current)+len(g)+len(props)+2>78 and current:
            out.append(current.strip()+" "+props);current=""
        current+=g+" "
    if current:out.append(current.strip()+" "+props)
    return out

def produce(c):
    storeys=int(c["storeys"])
    fck=int(str(c["concrete_grade"]).lstrip("M"))
    system=str(c["system"])
    grade=int(c["composite_steel_grade_mpa"])
    level=int(c["steel_ratio_pct"])
    soil=str(c["soil"])
    placement=str(c["placement"])
    repl=int(c["replacement_pct"])
    rc=section(fck,"RC",0,0)
    comp=section(fck,system,level,grade) if system!="RC" else rc
    composite=placement_mask(storeys,placement,repl)
    if len(composite)!=storeys*N_X*N_Z*repl//100:
        raise ValueError("placement mask mismatch")
    F=Path(DEST/c["case_id"][:4])
    F.mkdir(parents=True,exist_ok=True)
    out=F/(c["case_id"]+".std")
    lines=[
        "STAAD SPACE",
        f"* NEW RESEARCH CASE {c['case_id']}",
        "* SIMPLIFIED ELASTIC FRAME: no experimentally fitted cracked stiffness",
        "* CES I-core steel ratio percent; CFST steel-level tube thickness 12/14/16/18 mm",
        "START JOB INFORMATION","ENGINEER DATE 07-Dec-26","END JOB INFORMATION",
        "UNIT METER KN","JOINT COORDINATES"]
    for k in range(storeys+1):
        for i in range(N_X):
            for j in range(N_Z):
                lines.append(f"{node(k,i,j)} {BAY_X*i:.3f} {Y_STOREY*k:.3f} {BAY_Z*j:.3f}")
    # The connected x=10m, z=12m floor joint acts as control;
    # no unconnected artificial control nodes are introduced.
    lines+=["MEMBER INCIDENCES"]
    m=0;rc_members=[];com_members=[]
    for k in range(1,storeys+1):
        for i in range(N_X):
            for j in range(N_Z):
                m+=1
                lines.append(f"{m} {node(k-1,i,j)} {node(k,i,j)}")
                (com_members if (k,i,j) in composite else rc_members).append(m)
    ncols=m
    length_floor=0.0
    beam_member_count=0
    for k in range(1,storeys+1):
        for i in range(N_X-1):
            for j in range(N_Z):
                m+=1;beam_member_count+=1
                lines.append(f"{m} {node(k,i,j)} {node(k,i+1,j)}")
        for i in range(N_X):
            for j in range(N_Z-1):
                m+=1;beam_member_count+=1
                lines.append(f"{m} {node(k,i,j)} {node(k,i,j+1)}")
    beam_ids=list(range(ncols+1,m+1))
    lines+=["MEMBER PROPERTY"]
    if rc_members:lines+=section_line(rc_members,rc)
    if com_members:lines+=section_line(com_members,comp)
    # Full dimensional beam props (Y vertical 550mm, local Z width 300mm).
    lines += [f"{ncols+1} TO {m} PRIS YD 0.55 ZD 0.30",
              "DEFINE MATERIAL START", "ISOTROPIC CONCRETE",
              f"E {rc['ec']:.2f}","POISSON 0.2","DENSITY 25",
              "DAMP 0.05","END DEFINE MATERIAL",
              "CONSTANTS","MATERIAL CONCRETE ALL",
              "SUPPORTS","1 TO 30 FIXED"]
    for k in range(1,storeys+1):
        first=node(k,0,0)
        last=node(k,N_X-1,N_Z-1)
        lines.append(f"DEPENDENT ZX CONTROL {node(k,2,2)} JOINT {first} TO {last}")
    lines += ["CUT OFF MODE SHAPE 12"]
    # Tributary floor mass: concrete slab + superimposed DL + partial live load,
    # actual beam selfweight and one complete vertical storey for each floor.
    beam_w=0.30*0.55*DENS_CONC
    nodal={}
    for k in range(1,storeys+1):
        for i in range(N_X):
            for j in range(N_Z):
                tributary_x=BAY_X*(0.5 if i in (0,N_X-1) else 1)
                tributary_z=BAY_Z*(0.5 if j in (0,N_Z-1) else 1)
                slab_w=tributary_x*tributary_z*(
                    MASS_AREA_SLAB*DENS_CONC + FLOOR_SIDL +
                    FLOOR_LL*FLOOR_LIVE_FOR_SEISMIC)
                beam_len_x=(0.5 if i in (0,N_X-1) else 1)*BAY_X
                beam_len_z=(0.5 if j in (0,N_Z-1) else 1)*BAY_Z
                beam_share=(beam_len_x+beam_len_z)*beam_w
                col=(comp if (k,i,j) in composite else rc)
                col_share=Y_STOREY*col["weight_per_m"]
                nodal[(k,i,j)]=slab_w+beam_share+col_share
    heights=list(range(1,storeys+1))
    floor_W={k:sum(v for (kk,i,j),v in nodal.items() if kk==k) for k in heights}
    W=sum(floor_W.values())
    # IS 1893 (Part 1):2016 Cl. 7.6.2(a): bare RC MRF 0.075,
    # and RC-steel composite moment-resisting frames 0.080.
    T_code=(0.075 if system=="RC" else 0.080)*(storeys*Y_STOREY)**0.75
    Sa=spectrum(soil,T_code)
    Ah=(Z/2)*(I/R)*Sa
    V=Ah*W
    denom=sum(floor_W[k]*(k*Y_STOREY)**2 for k in heights)
    floor_V={k:V*floor_W[k]*(k*Y_STOREY)**2/denom for k in heights}
    assert abs(sum(floor_V.values())-V)<1e-7
    lines+=["LOAD 1 LOADTYPE None TITLE MODAL_SEISMIC_MASS","JOINT LOAD"]
    for (k,i,j),w in nodal.items():
        lines.append(f"{node(k,i,j)} FX {w:.8f} FY {w:.8f} FZ {w:.8f}")
    lines.append("MODAL CALCULATION REQUESTED")
    for number,direction in ((2,"FX"),(3,"FZ")):
        lines += [f"LOAD {number} LOADTYPE Seismic TITLE EQ_{direction}",
                  "JOINT LOAD"]
        for (k,i,j),w in nodal.items():
            force=floor_V[k]*w/floor_W[k]
            lines.append(f"{node(k,i,j)} {direction} {force:.8f}")
    lines+=["PERFORM ANALYSIS",
            # Joint displacements printed for all active columns at all floor levels.
            f"PRINT JOINT DISPLACEMENTS LIST 31 TO {(storeys+1)*30}",
            "PRINT SUPPORT REACTIONS LIST 1 TO 30","FINISH"]
    out.write_text("\n".join(lines)+"\n",encoding="ascii")
    slab_vol=600*MASS_AREA_SLAB*storeys
    beam_vol=beam_member_count*((BAY_X*24+BAY_Z*25)/49)*(0.3*0.55) # 24 x-bars, 25 z-bars per floor
    col_conc=(len(rc_members)*rc["concrete_area"]+len(com_members)*comp["concrete_area"])*Y_STOREY
    col_steel=(len(com_members)*comp["structural_area"])*Y_STOREY
    rc_rebar=(len(rc_members)*rc["rebar_area"])*Y_STOREY
    conc_vol=slab_vol+beam_vol+col_conc
    rebar_mass=rc_rebar/DENS_STEEL*DENS_STEEL*1000/G if False else rc_rebar*(DENS_STEEL/G)*1000
    # kN/m3 divided by g -> tonnes/m3, times 1000 -> kg/m3.
    structural_mass=col_steel*(DENS_STEEL/G)*1000
    conc_mass=conc_vol*(DENS_CONC/G)*1000
    cost=(conc_vol*PRICE_CONC+rebar_mass*PRICE_REBAR+
          structural_mass*PRICE_STRUCT_STEEL.get(grade,95))
    carbon=(conc_vol*CO2_CONC+rebar_mass*CO2_REBAR+structural_mass*CO2_STEEL)
    return dict(case_id=c["case_id"],file=str(out),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                storeys=storeys,soil=soil,system=system,placement=placement,
                replacement_pct=repl,steel_level=level,steel_grade=grade,
                actual_composite_fraction=len(composite)/(30*storeys),
                n_nodes=(storeys+1)*30,n_members=m,n_columns=ncols,
                n_composite_columns=len(com_members),
                empirical_code_period_s=T_code,
                mode_period_used_for_base_shear="EMPIRICAL_IS1893_NOT_MODAL",
                spectrum_sa_over_g=Sa,seismic_coefficient=Ah,
                design_base_shear_kn=V,seismic_weight_kn=W,
                concrete_volume_m3=conc_vol,rebar_mass_kg=rebar_mass,
                structural_steel_mass_kg=structural_mass,
                estimated_material_cost_inr=cost,embodied_carbon_kgco2e=carbon,
                cfst_tube_mm=comp.get("thickness_m",0)*1000,
                ces_flange_thickness_mm=comp.get("ces_tf_m",0)*1000,
                status="GENERATED_NOT_ANALYSED")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--limit",type=int,default=0)
    args=parser.parse_args()
    with GRID.open(newline="",encoding="utf-8") as f:
        full=list(csv.DictReader(f))
    if args.pilot:
        full=[next(c for c in full if int(c["storeys"])==s and c["soil"]=="SM" and
                 c["concrete_grade"]=="M30" and c["system"]==sys and
                 c["placement"]==placement and int(c["steel_ratio_pct"])==level and
                 int(c["replacement_pct"])==r)
              for s,sys,placement,r,level in [
                  (6,"RC","NONE",0,0),
                  (6,"CES","LS",25,4),
                  (8,"CFST","EF",50,6),
                  (12,"CFST","FF",100,8)]]
    elif args.limit>0:full=full[:args.limit]
    rows=[]
    for j,c in enumerate(full):
        rows.append(produce(c))
        if (j+1)%200==0:print("GENERATED",j+1,flush=True)
    manifest=DEST/("pilot_fe_manifest.csv" if args.pilot else
                   "generated_fe_manifest.csv")
    with manifest.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print("MANIFEST",manifest,"COUNT",len(rows),flush=True)
if __name__=="__main__":main()
