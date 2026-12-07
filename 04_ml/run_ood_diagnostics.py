"""OOD diagnostics for independently simulated 14-storey models.
No threshold is interpreted as a measure of structural safety.
"""
import json,math,sys
from pathlib import Path
import joblib,numpy as np,pandas as pd,torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score,average_precision_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"04_ml"))
import run_mechxai as ml
DATA=ROOT/"03_results"/"publication_dataset"
OUT=ROOT/"04_ml"
def main():
    src=ROOT/"03_results"/"fe_ood14_verified.csv"
    if not src.exists():
        raise SystemExit("No OOD FE results; OOD diagnostics not generated")
    ood=pd.read_csv(src,keep_default_na=False)
    if len(ood)!=250 or ood.case_id.nunique()!=250:
        raise SystemExit(f"Requires 250 independently analysed OOD cases; got {len(ood)}")
    orig=pd.read_csv(DATA/"fe_ground_truth_5016.csv",keep_default_na=False)
    trainids=ml.partitions(orig)
    fit=trainids["fit"];test=trainids["test"]
    ood=ood.copy()
    ood["concrete_grade"]=ood.case_id.str.extract(r"_(M(?:30|40|50))_")[0]
    ood["physical_group_id"]=ood.case_id.str.replace(r"_G(?:250|350|0)$","",regex=True)
    # Derived reference ratios are not evaluated without a 14-storey RC FE baseline.
    for t in ("cost_ratio","carbon_ratio","efficiency_index"):
        ood[t]=float(orig.iloc[fit][t].median())
    df=pd.concat([orig,ood],ignore_index=True)
    p=ml.Prepared(df,fit)
    chk=OUT/"MechXAI_full_seed_42.pt"
    if not chk.exists():raise SystemExit("Trained model checkpoint missing")
    state=torch.load(chk,map_location=ml.DEVICE,weights_only=True)
    net=ml.DualInputNet(p.tab.shape[1],variant="full").to(ml.DEVICE)
    net.load_state_dict(state["weights"])
    net.eval()
    oodidx=np.arange(len(orig),len(df),dtype=np.int64)
    pred_id,emb_id=ml.predict(net,p,test,embedding=True)
    pred_ood,emb_ood=ml.predict(net,p,oodidx,embedding=True)
    _,emb_fit=ml.predict(net,p,fit,embedding=True)
    shrink=LedoitWolf().fit(emb_fit)
    def score(emb):
        v=emb-shrink.location_
        return np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",v,shrink.precision_,v)))
    score_id=score(emb_id);score_ood=score(emb_ood)
    labels=np.r_[np.zeros(len(test),dtype=int),np.ones(len(oodidx),dtype=int)]
    scores=np.r_[score_id,score_ood]
    auc=roc_auc_score(labels,scores)
    ap=average_precision_score(labels,scores)
    # Stratified *physical-design-group* bootstrap. E250/E350 duplicates are
    # sampled together, so two steel-grade labels do not act as independent evidence.
    orig_group=orig.iloc[test].physical_group_id.to_numpy()
    ood_group=ood.physical_group_id.to_numpy()
    groups0={key:np.where(orig_group==key)[0] for key in pd.unique(orig_group)}
    groups1={key:np.where(ood_group==key)[0] for key in pd.unique(ood_group)}
    keys0=np.asarray(list(groups0),dtype=object)
    keys1=np.asarray(list(groups1),dtype=object)
    rng=np.random.default_rng(2026);boot_auc=[];boot_ap=[]
    for _ in range(1500):
        drawn0=rng.choice(keys0,len(keys0),replace=True)
        drawn1=rng.choice(keys1,len(keys1),replace=True)
        ix0=np.concatenate([groups0[key] for key in drawn0])
        ix1=len(test)+np.concatenate([groups1[key] for key in drawn1])
        ix=np.r_[ix0,ix1]
        boot_auc.append(roc_auc_score(labels[ix],scores[ix]))
        boot_ap.append(average_precision_score(labels[ix],scores[ix]))
    targets=ml.TARGS[:4]
    stdev=orig.iloc[fit][targets].std(ddof=0).to_numpy(float)
    yid=orig.iloc[test][targets].to_numpy(float)
    yood=ood[targets].to_numpy(float)
    e_id=np.mean(np.abs(yid-pred_id[:,:4])/stdev[None,:],axis=1)
    e_ood=np.mean(np.abs(yood-pred_ood[:,:4])/stdev[None,:],axis=1)
    row={"domain_flag":"Mahalanobis embedding distance",
         "n_in_domain":len(test),"n_ood":len(oodidx),
         "auroc":auc,"auroc_ci_low":np.quantile(boot_auc,.025),
         "auroc_ci_high":np.quantile(boot_auc,.975),
         "auprc":ap,"auprc_ci_low":np.quantile(boot_ap,.025),
         "auprc_ci_high":np.quantile(boot_ap,.975),
         "mean_error_ID":float(e_id.mean()),"mean_error_OOD":float(e_ood.mean()),
         "mean_score_ID":float(score_id.mean()),"mean_score_OOD":float(score_ood.mean())}
    pd.DataFrame([row]).to_csv(OUT/"Table_OOD_Diagnostics.csv",index=False)
    pd.DataFrame({"case_id":np.r_[orig.iloc[test].case_id.values,ood.case_id.values],
      "domain":np.where(labels==0,"in_domain","14_storey_OOD"),
      "score":scores,"structural_nMAE":np.r_[e_id,e_ood]}).to_csv(
          OUT/"OOD_Challenge_Diagnostics_Per_Case.csv",index=False)
    per_target=[]
    for j,t in enumerate(targets):
        for domain,true,pred in (("test",yid,pred_id),("OOD14",yood,pred_ood)):
            per_target.append({"domain":domain,"target":t,"n":len(true),
                "r2":ml.r2_score(true[:,j],pred[:,j]),
                "nrmse":np.sqrt(np.mean((true[:,j]-pred[:,j])**2))/stdev[j],
                "nmae":np.mean(abs(true[:,j]-pred[:,j]))/stdev[j]})
    pd.DataFrame(per_target).to_csv(OUT/"Table_OOD_Actual_Target_Errors.csv",index=False)
    audit={"status":"COMPLETED_NO_SAFETY_CLAIMS","case_n":len(ood),
           "score_source":"Mahalanobis in 128-dimensional fused embedding",
           "fit_only_covariance":True,"confidence_interval":"Stratified physical-design-group bootstrap, 1500 resamples",
           "seed":2026,"stats":row}
    (OUT/"ood_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print("OOD_DIAGNOSTICS",json.dumps(row,indent=2),flush=True)
if __name__=="__main__":main()
