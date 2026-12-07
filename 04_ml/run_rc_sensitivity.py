"""RC-reference count sensitivity; group-disjoint train/test, five seeds, four folds.
Provides empirical evidence rather than reusing unreproduced numbers from prior drafts.
"""
import json,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupShuffleSplit, KFold
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"03_results"/"publication_dataset"/"fe_ground_truth_5016.csv"
OUT=ROOT/"04_ml"
sys.path.insert(0,str(OUT))
import run_mechxai as ml
def main():
    df=pd.read_csv(DATA,keep_default_na=False)
    rc=np.flatnonzero(df.system.values=="RC")
    comp=np.flatnonzero(df.system.values!="RC")
    assert len(rc)==24 and len(comp)==4992
    targets=ml.TARGS[:4]
    Xnum=df[ml.NUM].copy()
    Xcat=df[ml.CAT].copy()
    Y=df[targets].to_numpy(float)
    summaries=[]
    records=[]
    for seed in ml.SEEDS:
        group_split=GroupShuffleSplit(n_splits=1,test_size=.11,random_state=seed)
        ctrain,cval=next(group_split.split(comp,groups=df.iloc[comp].physical_group_id))
        trc=comp[ctrain];valc=comp[cval]
        rc_idx=np.array(rc)
        splitter=KFold(n_splits=4,shuffle=True,random_state=seed)
        for nrc in (6,12,18):
            all_rc_preds=[];all_rc_truth=[];all_comp_preds=[];all_comp_truth=[]
            for fold,(rc_train,rc_test) in enumerate(splitter.split(rc_idx)):
                rnd=np.random.default_rng(seed+1000*nrc+fold)
                rc_train_id=rnd.choice(rc_idx[rc_train],size=nrc,replace=False)
                fit_idx=np.r_[trc,rc_train_id]
                ohe=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
                scaler=StandardScaler().fit(Xnum.iloc[fit_idx])
                ohe.fit(Xcat.iloc[fit_idx])
                X=np.column_stack([scaler.transform(Xnum),ohe.transform(Xcat)])
                sy=StandardScaler().fit(Y[fit_idx])
                yy=sy.transform(Y)
                model=ExtraTreesRegressor(n_estimators=200,min_samples_leaf=1,
                                          n_jobs=10,random_state=seed*10+fold)
                model.fit(X[fit_idx],yy[fit_idx])
                pred_rc=sy.inverse_transform(model.predict(X[rc_idx[rc_test]]))
                pred_comp=sy.inverse_transform(model.predict(X[valc]))
                all_rc_preds.append(pred_rc);all_rc_truth.append(Y[rc_idx[rc_test]])
                all_comp_preds.append(pred_comp);all_comp_truth.append(Y[valc])
            rc_p=np.vstack(all_rc_preds);rc_y=np.vstack(all_rc_truth)
            cp=np.vstack(all_comp_preds);cy=np.vstack(all_comp_truth)
            stdev=Y[trc].std(axis=0)
            errs=np.abs(rc_p-rc_y).mean(axis=0)/stdev
            comp_err=np.mean(np.abs(cp-cy)/stdev[None,:])
            rec={"seed":seed,"n_rc_training":nrc,"n_rc_evaluation":len(rc_y),
                 "n_composite_independent":len(valc),
                 "drift_nmae":errs[1],"roof_nmae":errs[2],
                 "shear_nmae":errs[3],"period_nmae":errs[0],
                 "ces_cfst_nmae":comp_err}
            records.append(rec)
            print("RC_SENSITIVITY",rec,flush=True)
    frame=pd.DataFrame(records)
    frame.to_csv(OUT/"RC_Sensitivity_Seed_Results.csv",index=False)
    out=[]
    for nrc,g in frame.groupby("n_rc_training"):
        r={"RC training":nrc,"RC evaluated":24}
        for name,col in [("Period nMAE","period_nmae"),("Drift nMAE","drift_nmae"),
                         ("Roof nMAE","roof_nmae"),("Shear nMAE","shear_nmae"),
                         ("CES/CFST nMAE","ces_cfst_nmae")]:
            r[name+" mean"]=g[col].mean()
            r[name+" SD"]=g[col].std(ddof=1)
        out.append(r)
    pd.DataFrame(out).to_csv(OUT/"Table_RC_Sensitivity.csv",index=False)
    (OUT/"rc_sensitivity_protocol.json").write_text(json.dumps({
        "algorithm":"ExtraTreesRegressor (200 trees)",
        "seeds":ml.SEEDS,"group_holdout":"11% composite physical design groups",
        "rc_evaluation":"4-fold RC CV, pooled across 24 unique cases per seed",
        "no_full_FE_reanalysis":"Uses independently verified FE output labels"
    },indent=2))
if __name__=="__main__":
    out=OUT/"Table_RC_Sensitivity.csv"
    seedfile=OUT/"RC_Sensitivity_Seed_Results.csv"
    if out.exists() and seedfile.exists() and len(pd.read_csv(seedfile))==15:
        print("RC_SENSITIVITY_REUSED_FULL_FIVE_SEED_RESULTS",flush=True)
    else:
        main()
