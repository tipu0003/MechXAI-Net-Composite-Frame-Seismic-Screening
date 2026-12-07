"""Assemble FE-backed 7-target dataset and exact duplicate-safe partitions.
Requires all 5016 STAAD.Pro runs to pass output and base-reaction verification.
"""
import csv,json,hashlib,math,sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parents[1]
RES=ROOT/"03_results"
OUT=RES/"publication_dataset"
OUT.mkdir(parents=True,exist_ok=True)
SEEDS=[42,123,2026,3407,9999]
TARGETS=["period_s","peak_drift_ratio","roof_displacement_mm",
         "base_reaction_x_kn","cost_ratio","carbon_ratio","efficiency_index"]
def build():
    source=RES/"fe_5016_verified.csv"
    if not source.exists():
        raise SystemExit("ABORT: no full verified FE dataset; do not construct manuscript results")
    df=pd.read_csv(source,keep_default_na=False)
    if len(df)!=5016 or df.case_id.nunique()!=5016:
        raise SystemExit(f"ABORT: expected 5016 verified cases; found {len(df)}")
    if df.isna().any().any():
        raise SystemExit("ABORT: missing values in FE results")
    df["concrete_grade"]=df["case_id"].str.extract(r"_(M(?:30|40|50))_")[0]
    key=["storeys","soil","concrete_grade"]
    rc=df[df.system=="RC"].set_index(key)
    if len(rc)!=24 or not rc.index.is_unique:
        raise SystemExit("RC reference not unique for each storey/soil/grade")
    for suffix,field in [
        ("cost","estimated_material_cost_inr"),
        ("carbon","embodied_carbon_kgco2e"),
        ("drift","peak_drift_ratio"),
        ("roof","roof_displacement_mm")]:
        match=df.set_index(key).index.map(rc[field])
        if np.any(pd.isna(match)) or np.any(np.asarray(match,dtype=float)<=0):
            raise SystemExit("Missing positive RC matched "+suffix)
        df["RC_"+suffix]=np.asarray(match,dtype=float)
    df["cost_ratio"]=df.estimated_material_cost_inr/df.RC_cost
    df["carbon_ratio"]=df.embodied_carbon_kgco2e/df.RC_carbon
    df["drift_reduction_pct"]=100*(1-df.peak_drift_ratio/df.RC_drift)
    df["roof_reduction_pct"]=100*(1-df.roof_displacement_mm/df.RC_roof)
    df["efficiency_index"]=0.90*(1+df.drift_reduction_pct/100+
                                 df.roof_reduction_pct/100)/(df.cost_ratio+df.carbon_ratio)
    if not np.isfinite(df[TARGETS].to_numpy(dtype=float)).all():
        raise SystemExit("Invalid derived target")
    assert np.allclose(df[df.system=="RC"].cost_ratio,1)
    assert np.allclose(df[df.system=="RC"].carbon_ratio,1)
    assert np.allclose(df[df.system=="RC"].drift_reduction_pct,0)
    assert np.allclose(df[df.system=="RC"].roof_reduction_pct,0)
    assert np.allclose(df[df.system=="RC"].efficiency_index,.45)
    # Group by physical model: E250/E350 share Es=200GPa and differ only in
    # assumed unit cost. Keep both grades in same partition to avoid leakage.
    df["physical_group_id"]=df.case_id.str.replace(r"_G(?:250|350|0)$","",regex=True)
    n_group=df.groupby("physical_group_id").size()
    if not set(n_group.unique()).issubset({1,2}):
        raise SystemExit("Unrecognized duplicate-group structure")
    rc_groups=df[df.system=="RC"].physical_group_id.unique().tolist()
    comp_groups=df[df.system!="RC"].groupby("physical_group_id",as_index=False).first()
    assert len(rc_groups)==24 and len(comp_groups)==2496
    comp_groups["stratum"]=(comp_groups.storeys.astype(str)+"_"+
                            comp_groups.soil.astype(str)+"_"+
                            comp_groups.system.astype(str))
    g_ids=comp_groups.physical_group_id.to_numpy()
    strata=comp_groups.stratum.to_numpy()
    # Split composite pairs as whole units, exact 1747/374/375 groups.
    g_devcal,g_test=train_test_split(g_ids,test_size=375,random_state=SEEDS[0],
                                    stratify=strata)
    label_by_group=dict(zip(g_ids,strata))
    g_dev,g_cal=train_test_split(
        g_devcal,test_size=374,random_state=SEEDS[1],
        stratify=[label_by_group[x] for x in g_devcal])
    # RC singleton groups used to match the published 3511/752/753 *sizes*
    rc_random=np.random.default_rng(42).permutation(rc_groups)
    rc_dev=rc_random[:17];rc_cal=rc_random[17:21];rc_test=rc_random[21:]
    g_fit,g_early=train_test_split(
        g_dev,test_size=174,random_state=SEEDS[2],
        stratify=[label_by_group[x] for x in g_dev])
    rc_fit=rc_dev[:13];rc_early=rc_dev[13:17]
    group_map={
        "development":set(g_dev)|set(rc_dev),
        "calibration":set(g_cal)|set(rc_cal),
        "test":set(g_test)|set(rc_test),
        "fit":set(g_fit)|set(rc_fit),
        "early_stopping":set(g_early)|set(rc_early)
    }
    expected={"development":3511,"calibration":752,"test":753,
              "fit":3159,"early_stopping":352}
    sets={}
    for name,groups in group_map.items():
        part=df[df.physical_group_id.isin(groups)].copy()
        if len(part)!=expected[name]:
            raise SystemExit(f"Split size error {name} actual {len(part)}, expected {expected[name]}")
        part[["case_id","physical_group_id","storeys","soil","system",
              "concrete_grade"]].to_csv(OUT/("split_"+name+".csv"),index=False)
        sets[name]=set(part.case_id)
    for x,y in [("development","calibration"),("development","test"),
                ("calibration","test"),("fit","early_stopping")]:
        assert not sets[x]&sets[y],(x,y)
        assert not group_map[x]&group_map[y],(x,y)
    assert sets["fit"]|sets["early_stopping"]==sets["development"]
    group_protocols=[]
    for dimension in ["storeys","soil","placement"]:
        for level,part in df.groupby(dimension):
            q=part[["case_id","physical_group_id"]].copy()
            q.insert(0,"dimension",dimension);q.insert(1,"held_out",str(level))
            group_protocols.append(q)
    pd.concat(group_protocols).to_csv(OUT/"grouped_holdout_case_ids.csv",index=False)
    df.to_csv(OUT/"fe_ground_truth_5016.csv",index=False,float_format="%.10g")
    df[["case_id"]+TARGETS].to_csv(OUT/"targets_5016.csv",index=False,float_format="%.10g")
    # Every statistic is sourced from FE outputs; never round until presentation.
    groups=(df.groupby(["system","storeys"],as_index=False)
              .agg(n=("period_s","size"), period_min_s=("period_s","min"),
                   period_median_s=("period_s","median"),
                   period_max_s=("period_s","max"),
                   median_drift=("peak_drift_ratio","median"),
                   median_roof_mm=("roof_displacement_mm","median"),
                   median_shear_kn=("base_reaction_x_kn","median"),
                   avg_cost_ratio=("cost_ratio","mean"),
                   avg_carbon_ratio=("carbon_ratio","mean")))
    groups.to_csv(OUT/"Table_N1_12group_actual_modal_and_response.csv",index=False)
    audits={
      "status":"FE_GROUND_TRUTH_VALIDATED",
      "n_total":len(df),
      "n_modal":len(df),"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
      "n_rc":len(rc),"system_counts":dict(Counter(df.system)),
      "n_unique_physical_groups":int(n_group.size),
      "split_counts":expected,
      "cost_and_carbon_from_material_accounting":True,
      "base_shear_period_source":"Empirical IS 1893:2016: RC=0.075H^0.75; CES/CFST=0.080H^0.75; never the modal period",
      "observed_max_reaction_mismatch_x_pct":float(df.base_shear_abs_error_x_pct.max()),
      "observed_max_reaction_mismatch_z_pct":float(df.base_shear_abs_error_z_pct.max()),
      "warning":"This is a NEW numerical study, not recovery of original model files or proof of original labels.",
      "seeds":SEEDS}
    (ROOT/"06_audit"/"FE_dataset_validation.json").write_text(
        json.dumps(audits,indent=2),encoding="utf-8")
    print(json.dumps(audits,indent=2))
if __name__=="__main__":build()
