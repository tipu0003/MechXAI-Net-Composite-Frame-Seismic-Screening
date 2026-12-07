"""Extract actual modal, static drift and roof displacements from STAAD .ANL outputs.
No values are interpolated or imputed for failed FE runs. Parse only 3 explicit load cases.
"""
from __future__ import annotations
import argparse,csv,math,re,json,statistics,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/"03_results"
MANIFEST=ROOT/"02_models"/"full_fe_inputs"
NUMBER=r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
REGEX=re.compile(r"^\s*(?:(\d+)\s+)?([123])\s+("+r"\s+".join([NUMBER]*6)+r")\s*$")

def parse_anl(path,storeys):
    doc=Path(path).read_text(encoding="cp1252",errors="replace")
    if "END OF THE STAAD.Pro RUN" not in doc:raise ValueError("Incomplete analysis report")
    if re.search(r"\*{2,3}\s*ERROR\b|\*{2,3}\s*WARNING\b",doc,re.I):
        raise ValueError("STAAD reported solver errors or warnings")
    disp=defaultdict(dict);reactions=defaultdict(dict)
    state=None;current_node=None
    errors=[]
    for line in doc.splitlines():
        if "JOINT DISPLACEMENT (CM" in line.upper():
            if state!="disp":current_node=None
            state="disp"
            continue
        if "SUPPORT REACTIONS -UNIT" in line.upper():
            if state!="reactions":current_node=None
            state="reactions"
            continue
        if "END OF THE STAAD.Pro RUN" in line:
            state=None;break
        if state not in ("disp","reactions"):continue
        m=REGEX.fullmatch(line)
        if m is None:continue
        node_txt,load_txt,data=m.groups()
        if node_txt is not None:
            current_node=int(node_txt)
        if current_node is None:
            continue
        load=int(load_txt)
        vals=tuple(float(v) for v in data.split())
        if len(vals)!=6:
            raise RuntimeError("bad data shape")
        destination=disp if state=="disp" else reactions
        destination[current_node][load]=vals
    if not disp or not reactions:
        raise ValueError(f"Missing displacement/reaction tables {len(disp)} {len(reactions)}")
    need=30*storeys
    for n in range(31,(storeys+1)*30+1):
        if n not in disp or 2 not in disp[n] or 3 not in disp[n]:
            raise ValueError(f"Missing static displacement at node {n}; {len(disp)} nodes read, expected {need}")
    for n in range(1,31):
        if n not in reactions or 2 not in reactions[n] or 3 not in reactions[n]:
            raise ValueError(f"Missing base reaction at {n}")
    dx={n:disp[n][2][0] for n in disp if 2 in disp[n]}
    dz={n:disp[n][3][2] for n in disp if 3 in disp[n]}
    def drift_field(values):
        out=[]
        for k in range(1,storeys+1):
            for p in range(1,31):
                n=k*30+p
                prev=(k-1)*30+p
                delta=abs(values[n] - (values[prev] if k>1 else 0.))
                out.append((delta/300.,k,p))
        return max(out),out
    (maxdrift_x,kx,px),dx_rows=drift_field(dx)
    (maxdrift_z,kz,pz),dz_rows=drift_field(dz)
    roof_x=10*max(abs(dx[n]) for n in range(storeys*30+1,(storeys+1)*30+1))
    roof_z=10*max(abs(dz[n]) for n in range(storeys*30+1,(storeys+1)*30+1))
    base_x=-sum(reactions[n][2][0] for n in range(1,31))
    base_z=-sum(reactions[n][3][2] for n in range(1,31))
    first=doc.index("CALCULATED FREQUENCIES FOR LOAD CASE")
    segment=doc[first:first+2500]
    modes=re.findall(r"(?m)^\s*(\d{1,2})\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*$",segment)
    if len(modes)<8:raise ValueError("Missing extracted mode frequencies")
    period=float(modes[0][2])
    return {
        "period_s":period,
        "n_modal_frequencies":len(modes),
        "peak_drift_ratio":max(maxdrift_x,maxdrift_z),
        "drift_x_ratio":maxdrift_x,
        "drift_z_ratio":maxdrift_z,
        "controlling_drift_axis":"X" if maxdrift_x>=maxdrift_z else "Z",
        "controlling_drift_storey":kx if maxdrift_x>=maxdrift_z else kz,
        "roof_displacement_mm":max(roof_x,roof_z),
        "roof_x_mm":roof_x,
        "roof_z_mm":roof_z,
        "base_reaction_x_kn":base_x,
        "base_reaction_z_kn":base_z,
        "n_displacement_nodes":len(disp),
        "n_support_nodes":len(reactions)
    }

def extract(scen):
    name=("pilot_fe_manifest.csv" if scen=="pilot" else
          "generated_ood14_manifest.csv" if scen=="challenge" else
          "generated_fe_manifest.csv")
    mpath=MANIFEST/name
    m=pd.read_csv(mpath,keep_default_na=False)
    good=[]
    bad=[]
    for i,row in m.iterrows():
        try:
            result=parse_anl(Path(row["file"]).with_suffix(".ANL"),int(row.storeys))
            rex=dict(row)
            rex.update(result)
            expected=float(row.design_base_shear_kn)
            rex["base_shear_abs_error_x_pct"]=100*abs(result["base_reaction_x_kn"]-expected)/expected
            rex["base_shear_abs_error_z_pct"]=100*abs(result["base_reaction_z_kn"]-expected)/expected
            if max(rex["base_shear_abs_error_x_pct"],rex["base_shear_abs_error_z_pct"])>0.15:
                raise ValueError(f"Base reaction mismatch {rex['base_shear_abs_error_x_pct']:.2f} / {rex['base_shear_abs_error_z_pct']:.2f}%")
            good.append(rex)
        except Exception as ex:
            bad.append({"case_id":row["case_id"],"error":repr(ex)})
        if (i+1)%300==0:
            print("PARSED",i+1,"PASS",len(good),"FAIL",len(bad),flush=True)
    output=RESULTS/("pilot_fe_verified.csv" if scen=="pilot" else
                    "fe_ood14_verified.csv" if scen=="challenge" else
                    "fe_5016_verified.csv")
    failures=RESULTS/("pilot_fe_failures.csv" if scen=="pilot" else
                      "fe_ood14_failures.csv" if scen=="challenge" else
                      "fe_5016_failures.csv")
    if good:pd.DataFrame(good).to_csv(output,index=False,float_format="%.10g")
    pd.DataFrame(bad,columns=["case_id","error"]).to_csv(failures,index=False)
    report={"stage":"PILOT" if scen=="pilot" else
             "OOD_CHALLENGE" if scen=="challenge" else "PRODUCTION",
            "cases_in_manifest":len(m),"verified_FE_records":len(good),
            "rejected_FE_records":len(bad),"verified_file":str(output),
            "first_failure_examples":bad[:12]}
    (ROOT/"06_audit"/("pilot_FE_extraction.json" if scen=="pilot" else
                       "OOD14_FE_extraction.json" if scen=="challenge" else
                       "full_FE_extraction.json")
    ).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)
    return 0 if not bad and good else 2
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--pilot",action="store_true")
    ap.add_argument("--challenge",action="store_true")
    args=ap.parse_args()
    sys.exit(extract("pilot" if args.pilot else "challenge" if args.challenge else "full"))
