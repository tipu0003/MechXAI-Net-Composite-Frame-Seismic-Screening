"""MechXAI-Net, trained only on FE-verified records.

Reproducibility: fixed split manifests, five seeds, train-only transformations,
independent test and calibration groups, no target-derived FE response inputs.
Outputs are numerical records, not manuscript claims until all audits pass.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,math,os,random,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch,torch.nn as nn,torch.nn.functional as F
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.metrics import r2_score,mean_squared_error,mean_absolute_error
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
import joblib
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"03_results"/"publication_dataset"
OUT=ROOT/"04_ml"
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/"02_models"))
import generate_full_fe as eng
TARGS=["period_s","peak_drift_ratio","roof_displacement_mm",
      "base_reaction_x_kn","cost_ratio","carbon_ratio","efficiency_index"]
LABELS=["Modal period","Peak drift","Roof displacement",
        "Base shear","Cost ratio","Carbon ratio","Efficiency index"]
SEEDS=[42,123,2026,3407,9999]
NUM=["storeys","replacement_pct","steel_level","steel_grade",
     "seismic_weight_kn","concrete_volume_m3","rebar_mass_kg",
     "structural_steel_mass_kg","cfst_tube_mm",
     "ces_flange_thickness_mm"]
CAT=["soil","system","placement","concrete_grade"]
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
CPU=min(12,max(2,os.cpu_count() or 4))
torch.set_num_threads(CPU)
if DEVICE=="cuda":
    torch.backends.cudnn.benchmark=True
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
def to_numpy(frame,indices):
    return frame.iloc[np.asarray(indices,dtype=int)][TARGS].to_numpy(dtype=np.float32)
def tensor_map(df):
    """13 x 14 x 30; floors above 12 are reserved for OOD challenge."""
    n=len(df);x=np.zeros((n,13,14,30),dtype=np.float32)
    for rownum,r in enumerate(df.itertuples(index=False)):
        fck=int(str(r.concrete_grade)[1:])
        storeys=int(r.storeys)
        if storeys>14:raise ValueError("14-floor tensor capacity exceeded")
        comps=eng.placement_mask(storeys,r.placement,int(r.replacement_pct))
        rc=eng.section(fck,"RC",0,0)
        if r.system!="RC":
            co=eng.section(fck,r.system,int(r.steel_level),int(r.steel_grade))
            e_stiff=float(np.mean([co["iy"],co["iz"]]))/np.mean([rc["iy"],rc["iz"]])
        else:e_stiff=1.0
        for s in range(1,storeys+1):
            for i in range(eng.N_X):
                for j in range(eng.N_Z):
                    p=i*eng.N_Z+j
                    iscomp=(s,i,j) in comps
                    typ=r.system if iscomp else "RC"
                    v=[
                        1.0,float(iscomp),float(typ=="RC"),
                        float(typ=="CES"),float(typ=="CFST"),
                        float(r.steel_level)/8 if iscomp else 0.,
                        fck/50.,
                        float(r.steel_grade)/350 if iscomp else 0.,
                        min(10.,e_stiff)/10 if iscomp else 0.1,
                        s/14.,
                        float(i in (0,4) or j in (0,5)),
                        float(i in (0,4) and j in (0,5)),
                        float(r.soil=="SS")]
                    x[rownum,:,s-1,p]=v
    return x

class DualInputNet(nn.Module):
    def __init__(self,tab_size,variant="full"):
        super().__init__()
        self.variant=variant
        self.cnn=nn.Sequential(nn.Conv2d(13,24,3,padding=1),nn.GELU(),
                               nn.Conv2d(24,40,3,padding=1),nn.GELU())
        self.fc_storeys=nn.Linear(40,64)
        self.pos=nn.Parameter(torch.zeros(1,14,64))
        layer=nn.TransformerEncoderLayer(d_model=64,nhead=4,
              dim_feedforward=128,dropout=.10,batch_first=True,activation="gelu")
        self.transformer=nn.TransformerEncoder(layer,num_layers=2,
                                               enable_nested_tensor=False)
        self.tab=nn.Sequential(nn.Linear(tab_size,128),nn.GELU(),nn.Dropout(.12),
                               nn.Linear(128,64),nn.GELU())
        fuse_dim=128 if variant in ("full","conv_only") else 64
        self.fuse=nn.Sequential(nn.Linear(fuse_dim,128),nn.GELU(),nn.Dropout(.15),
                                 nn.Linear(128,64),nn.GELU(),nn.Linear(64,7))
    def forward(self,xt,tab,return_embedding=False):
        if self.variant=="tabular":
            hidden=torch.zeros((len(tab),64),device=tab.device,dtype=tab.dtype)
        else:
            z=self.cnn(xt).mean(dim=-1).permute(0,2,1)
            z=self.fc_storeys(z)+self.pos
            active=xt[:,0,:,0]>.5
            if self.variant!="conv_only":
                z=self.transformer(z,src_key_padding_mask=~active)
            z=(z*active.unsqueeze(-1).float()).sum(1)/active.sum(1,keepdim=True).clamp_min(1)
            hidden=z
        if self.variant=="tensor_only":
            full=hidden
        else:
            tabfeat=self.tab(tab)
            full=tabfeat if self.variant=="tabular" else torch.cat([hidden,tabfeat],dim=1)
        pred=self.fuse(full)
        return (pred,full) if return_embedding else pred

def partitions(df):
    indices={}
    index=pd.Index(df.case_id)
    for part in ["fit","early_stopping","calibration","test","development"]:
        ids=pd.read_csv(DATA/f"split_{part}.csv").case_id
        ix=index.get_indexer(ids)
        if np.any(ix<0):raise ValueError("split ID missing")
        indices[part]=ix.astype(np.int64)
    return indices

class Prepared:
    def __init__(self,df,fit,xt_raw=None):
        self.df=df
        self.num_scaler=StandardScaler().fit(df.iloc[fit][NUM])
        self.cat_enc=OneHotEncoder(handle_unknown="ignore",sparse_output=False)
        self.cat_enc.fit(df.iloc[fit][CAT])
        a=self.num_scaler.transform(df[NUM])
        b=self.cat_enc.transform(df[CAT])
        self.tab=np.column_stack([a,b]).astype(np.float32)
        self.y_scaler=StandardScaler().fit(df.iloc[fit][TARGS])
        self.y=self.y_scaler.transform(df[TARGS]).astype(np.float32)
        self.xt=xt_raw if xt_raw is not None else tensor_map(df)
        self.xcuda=torch.as_tensor(self.xt,device=DEVICE)
        self.tcuda=torch.as_tensor(self.tab,device=DEVICE)
        self.ycuda=torch.as_tensor(self.y,device=DEVICE)
    def target_inverse(self,v):
        return self.y_scaler.inverse_transform(v)
    def dump_scalers(self,prefix):
        joblib.dump((self.num_scaler,self.cat_enc,self.y_scaler),str(prefix)+".joblib")

def fit_net(p,fit,early,seed,variant="full",max_epochs=150,patience=14,save=None):
    seed_all(seed)
    net=DualInputNet(p.tab.shape[1],variant=variant).to(DEVICE)
    optimizer=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-4)
    use_amp=DEVICE=="cuda"
    scaler=torch.amp.GradScaler("cuda",enabled=use_amp)
    best=float("inf");best_state=None;best_epoch=0;no_improve=0
    fit=torch.as_tensor(fit,device=DEVICE,dtype=torch.long)
    early=torch.as_tensor(early,device=DEVICE,dtype=torch.long)
    start=time.perf_counter()
    for epoch in range(max_epochs):
        net.train()
        perm=fit[torch.randperm(len(fit),device=DEVICE)]
        for batch in perm.split(512):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE,enabled=use_amp):
                pred=net(p.xcuda[batch],p.tcuda[batch])
                loss=F.smooth_l1_loss(pred,p.ycuda[batch],beta=1.)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
            scaler.step(optimizer);scaler.update()
        net.eval()
        with torch.no_grad(),torch.autocast(device_type=DEVICE,enabled=use_amp):
            lv=float(F.smooth_l1_loss(
                net(p.xcuda[early],p.tcuda[early]),p.ycuda[early]).item())
        if lv<best-1e-6:
            best=lv;best_epoch=epoch+1;no_improve=0
            best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        else:
            no_improve+=1
            if no_improve>=patience:break
    net.load_state_dict(best_state)
    net.eval()
    info={"seed":seed,"variant":variant,"epochs":best_epoch,
          "best_early_loss":best,"fit_seconds":round(time.perf_counter()-start,2)}
    if save:
        torch.save({"weights":best_state,"seed":seed,"variant":variant,
                    "tab_dim":p.tab.shape[1],"info":info},save)
    return net,info

def predict(net,p,idx,embedding=False):
    net.eval()
    idx=np.asarray(idx,dtype=int)
    pred=[];latent=[]
    with torch.no_grad():
        for block in np.array_split(idx,max(1,math.ceil(len(idx)/320))):
            with torch.autocast(device_type=DEVICE,enabled=DEVICE=="cuda"):
                ans=net(p.xcuda[block],p.tcuda[block],return_embedding=embedding)
            if embedding:
                y,h=ans
                latent.append(h.float().cpu().numpy())
            else:y=ans
            pred.append(y.float().cpu().numpy())
    transformed=np.concatenate(pred)
    if embedding:return p.target_inverse(transformed),np.concatenate(latent)
    return p.target_inverse(transformed)

def stats(actual,pred,fit_target_sd,method,split):
    rows=[]
    for j,t in enumerate(TARGS):
        a=actual[:,j];b=pred[:,j]
        rows.append({"method":method,"split":split,"target":t,"n":len(a),
            "r2":float(r2_score(a,b)) if np.std(a)>1e-9 else np.nan,
            "rmse":float(np.sqrt(np.mean((a-b)**2))),
            "mae":float(np.mean(abs(a-b))),
            "nrmse":float(np.sqrt(np.mean((a-b)**2))/fit_target_sd[j]),
            "nmae":float(np.mean(abs(a-b))/fit_target_sd[j]),
            "mape_pct":float(100*np.mean(abs(a-b)/np.maximum(abs(a),1e-8)))})
    return rows

def run_random(max_epochs=150):
    df=pd.read_csv(DATA/"fe_ground_truth_5016.csv",keep_default_na=False)
    idx=partitions(df)
    print("GPU",DEVICE,"RAM_INPUTS",len(df),"MAX_EPOCHS",max_epochs,flush=True)
    xt=tensor_map(df)
    prep=Prepared(df,idx["fit"],xt_raw=xt)
    prep.dump_scalers(OUT/"trained_scalers")
    fit_std=df.iloc[idx["fit"]][TARGS].std(ddof=0).to_numpy(float)
    pred_test=[];pred_cal=[];seeds_log=[]
    for s in SEEDS:
        path=OUT/f"MechXAI_full_seed_{s}.pt"
        net,info=fit_net(prep,idx["fit"],idx["early_stopping"],s,
                         save=path,max_epochs=max_epochs)
        testp=predict(net,prep,idx["test"])
        calp=predict(net,prep,idx["calibration"])
        pred_test.append(testp);pred_cal.append(calp)
        pd.DataFrame({"case_id":df.iloc[idx["test"]].case_id,
                      **{t:testp[:,j] for j,t in enumerate(TARGS)}}).to_csv(
                            OUT/f"prediction_test_seed_{s}.csv",index=False)
        seeds_log.append(info)
        print("SEED_RESULT",info,flush=True)
    y_test=to_numpy(df,idx["test"]);y_cal=to_numpy(df,idx["calibration"])
    ensemble_test=np.mean(pred_test,axis=0)
    ensemble_cal=np.mean(pred_cal,axis=0)
    test_sd=np.std(pred_test,axis=0,ddof=1)
    full=pd.DataFrame(stats(y_test,ensemble_test,fit_std,
                             "MechXAI-Ensemble","TEST"))
    full.to_csv(OUT/"Table_Main_Seven_Target_Test_Metrics.csv",index=False)
    pd.DataFrame({"case_id":df.iloc[idx["test"]].case_id.to_numpy(),
         **{f"true_{t}":y_test[:,j] for j,t in enumerate(TARGS)},
         **{f"pred_{t}":ensemble_test[:,j] for j,t in enumerate(TARGS)},
         **{f"ensemble_sd_{t}":test_sd[:,j] for j,t in enumerate(TARGS)}}).to_csv(
            OUT/"test_predictions_ensemble.csv",index=False)
    alpha=.1;n=len(y_cal)
    qrank=min(n,int(math.ceil((n+1)*(1-alpha))))
    errors=abs(y_cal-ensemble_cal)
    q=np.sort(errors,axis=0)[qrank-1]
    lo=ensemble_test-q;hi=ensemble_test+q
    coverage=np.mean((y_test>=lo)&(y_test<=hi),axis=0)
    rows=[{"target":t,"n_calibration":n,"n_test":len(y_test),
           "nominal_coverage":.90,"empirical_coverage":coverage[j],
           "mean_interval_width":2*q[j],"half_width":q[j]} for j,t in enumerate(TARGS)]
    pd.DataFrame(rows).to_csv(OUT/"Table_Conformal_Test_Coverage.csv",index=False)
    meta={"model":"DualInputCNNTransformer","tensor":"13x14x30",
          "seed_results":seeds_log,"split_counts":{k:len(v) for k,v in idx.items()},
          "training_scale_source":"FIT_ONLY","targets":TARGS,
          "calibration_distinct_from_early_stopping":True,
          "test_metric_mean_r2_structural":float(full.iloc[:4].r2.mean()),
          "test_metric_mean_r2_derived":float(full.iloc[4:].r2.mean()),
          "test_metric_mean_r2_all":float(full.r2.mean())}
    (OUT/"model_training_audit.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    pd.DataFrame({"case_id":df.iloc[idx["calibration"]].case_id,
         **{f"true_{t}":y_cal[:,j] for j,t in enumerate(TARGS)},
         **{f"pred_{t}":ensemble_cal[:,j] for j,t in enumerate(TARGS)}}).to_csv(
            OUT/"calibration_predictions.csv",index=False)
    with open(OUT/"train_manifest.json","w") as f:
        json.dump({"seeds":SEEDS,"max_epochs":max_epochs,
                   "split_manifest":str(DATA/"split_fit.csv")},f,indent=2)
    print("FINAL_ENSEMBLE",meta["test_metric_mean_r2_all"],flush=True)
    return df,idx,xt,prep,pred_test,ensemble_test

def run_baselines():
    df=pd.read_csv(DATA/"fe_ground_truth_5016.csv",keep_default_na=False)
    idx=partitions(df)
    p=Prepared(df,idx["fit"],xt_raw=np.zeros((len(df),13,14,30),np.float32))
    actual=to_numpy(df,idx["test"])
    train_sd=df.iloc[idx["fit"]][TARGS].std(ddof=0).to_numpy(float)
    models={
      "RandomForest":RandomForestRegressor(n_estimators=420,min_samples_leaf=1,
                          max_features=0.9,n_jobs=min(12,CPU),random_state=42),
      "ExtraTrees":ExtraTreesRegressor(n_estimators=420,min_samples_leaf=1,
                          n_jobs=min(12,CPU),random_state=42),
      "HistGradientBoosting":MultiOutputRegressor(
            HistGradientBoostingRegressor(max_iter=450,max_leaf_nodes=31,
               learning_rate=.065,random_state=42),n_jobs=7),
      "SVR_RBF":MultiOutputRegressor(SVR(C=60,gamma="scale",epsilon=.03),n_jobs=7),
      "MLP":MLPRegressor(hidden_layer_sizes=(160,96),alpha=1e-4,
                early_stopping=True,max_iter=450,random_state=42)}
    try:
        from xgboost import XGBRegressor
        models["XGBoost"]=MultiOutputRegressor(XGBRegressor(
                n_estimators=650,max_depth=5,learning_rate=.055,
                subsample=.9,colsample_bytree=.95,
                n_jobs=2,tree_method="hist",random_state=42),n_jobs=4)
    except ImportError:pass
    rows=[]
    for name,model in models.items():
        start=time.perf_counter()
        model.fit(p.tab[idx["fit"]],p.y[idx["fit"]])
        pred=p.target_inverse(model.predict(p.tab[idx["test"]]))
        rows.extend(stats(actual,pred,train_sd,name,"TEST"))
        print("BASELINE",name,"secs",round(time.perf_counter()-start,1),flush=True)
    pd.DataFrame(rows).to_csv(OUT/"Table_Baseline_Seven_Target_Test_Metrics.csv",index=False)

def run_ablations(max_epochs=125):
    df=pd.read_csv(DATA/"fe_ground_truth_5016.csv",keep_default_na=False)
    idx=partitions(df)
    p=Prepared(df,idx["fit"])
    sd=df.iloc[idx["fit"]][TARGS].std(ddof=0).to_numpy(float)
    rows=[];timings=[]
    y=to_numpy(df,idx["test"])
    for variant in ["full","tabular","tensor_only","conv_only"]:
        for seed in SEEDS[:3]:
            net,info=fit_net(p,idx["fit"],idx["early_stopping"],seed,
                           variant=variant,max_epochs=max_epochs,patience=12)
            pred=predict(net,p,idx["test"])
            rows.extend(stats(y,pred,sd,f"{variant}_seed{seed}","TEST"))
            timings.append(info)
            print("ABLATION",variant,seed,info["best_early_loss"],flush=True)
    pd.DataFrame(rows).to_csv(OUT/"Table_Ablation_All_Targets.csv",index=False)
    (OUT/"ablation_training_audit.json").write_text(json.dumps(timings,indent=2))

def run_grouped(max_epochs=105):
    df=pd.read_csv(DATA/"fe_ground_truth_5016.csv",keep_default_na=False)
    xt=tensor_map(df)
    rows=[]
    for dim in ("storeys","soil","placement"):
        for val in sorted(df[dim].unique()):
            test=np.flatnonzero(df[dim].values==val)
            train=np.flatnonzero(df[dim].values!=val)
            if len(test)<20:continue
            # Hold-out is excluded from all scaling and fitting.
            # Nested stopping partition drawn from training physical groups.
            from sklearn.model_selection import GroupShuffleSplit
            groups=df.iloc[train].physical_group_id
            gss=GroupShuffleSplit(n_splits=1,test_size=.11,random_state=42)
            f,v=next(gss.split(train,groups=groups))
            fit=train[f];early=train[v]
            p=Prepared(df,fit,xt_raw=xt)
            sd=df.iloc[fit][TARGS].std(ddof=0).to_numpy(float)
            y=to_numpy(df,test)
            for seed in SEEDS:
                net,info=fit_net(p,fit,early,seed,max_epochs=max_epochs,patience=12)
                pred=predict(net,p,test)
                block=stats(y,pred,sd,"MechXAI","GROUPED")
                for row in block:
                    row.update(group_dimension=dim,held_out_group=str(val),
                               seed=seed)
                rows.extend(block)
                print("HOLDOUT",dim,val,seed,"T1_R2",block[0]["r2"],
                       "DRIFT_R2",block[1]["r2"],flush=True)
                pd.DataFrame(rows).to_csv(OUT/"Table_Group_Holdouts_By_Seed.csv",index=False)
    if rows:
        data=pd.DataFrame(rows)
        agg=(data.groupby(["group_dimension","held_out_group","target"])
                 [["r2","nrmse","nmae"]].agg(["mean","std"]))
        agg.columns=["_".join(x) for x in agg.columns]
        agg.reset_index().to_csv(OUT/"Table_Group_Holdouts_Mean_SD.csv",index=False)

def run_learning_curves(max_epochs=110):
    df=pd.read_csv(DATA/"fe_ground_truth_5016.csv",keep_default_na=False)
    ids=partitions(df)
    xt=tensor_map(df)
    rows=[]
    for pct in [25,50,75,100]:
        fit_full=ids["fit"]
        n=max(25,int(round(len(fit_full)*pct/100)))
        subs=np.random.default_rng(3407).choice(fit_full,size=n,replace=False)
        p=Prepared(df,subs,xt_raw=xt)
        for seed in SEEDS[:3]:
            net,info=fit_net(p,subs,ids["early_stopping"],seed,
                             max_epochs=max_epochs,patience=12)
            test=ids["test"]
            sd=df.iloc[subs][TARGS].std(ddof=0).to_numpy(float)
            y=to_numpy(df,test);yp=predict(net,p,test)
            metrics=stats(y,yp,sd,"MechXAI","TEST")
            for row in metrics:
                row.update(percent=pct,seed=seed)
            rows.extend(metrics)
            print("LEARNING_CURVE",pct,seed,flush=True)
    pd.DataFrame(rows).to_csv(OUT/"Figure_Training_Size_Learning_Curves_Data.csv",index=False)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage",choices=["smoke","random","baselines","ablations",
                                        "grouped","curves","all"],default="smoke")
    ap.add_argument("--max-epochs",type=int,default=150)
    a=ap.parse_args()
    if a.stage=="smoke":
        import pandas as pd
        x=pd.read_csv(ROOT/"02_models"/"design_grid_5016.csv")
        s=x.iloc[[0,100,1000,3200]].copy()
        # The designer-level smoke test does not perform FE prediction.
        s=s.rename(columns={"steel_ratio_pct":"steel_level",
                            "composite_steel_grade_mpa":"steel_grade"})
        s["concrete_grade"]=s.concrete_grade
        t=tensor_map(s)
        net=DualInputNet(tab_size=21).to(DEVICE)
        with torch.no_grad():
            y=net(torch.tensor(t,device=DEVICE),
                  torch.randn(len(s),21,device=DEVICE))
        print("SMOKE_TENSOR",t.shape,"OUTPUT",y.shape,
              "FINITE",torch.isfinite(y).all().item(),flush=True)
        return
    if not (DATA/"fe_ground_truth_5016.csv").exists():
        raise SystemExit("BLOCKED: FE dataset not verified and assembled yet.")
    if a.stage in ("random","all"):run_random(a.max_epochs)
    if a.stage in ("baselines","all"):run_baselines()
    if a.stage in ("ablations","all"):run_ablations(min(130,a.max_epochs))
    if a.stage in ("grouped","all"):run_grouped(min(110,a.max_epochs))
    if a.stage in ("curves","all"):run_learning_curves(min(110,a.max_epochs))
if __name__=="__main__":main()
