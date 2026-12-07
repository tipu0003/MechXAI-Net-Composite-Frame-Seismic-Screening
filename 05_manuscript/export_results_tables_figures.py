"""Publication tables and vector figures, generated only from verified FE / ML outputs.

All plotted points correspond to stored FE or training results; no placeholders in results.
This script must not run before fe_ground_truth_5016.csv exists.
"""
from __future__ import annotations
import json,math,os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"03_results"/"publication_dataset"
ML=ROOT/"04_ml"
OUT=ROOT/"05_manuscript"
FIG=OUT/"figures"
TAB=OUT/"tables"
for p in (FIG,TAB):p.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,
 "axes.labelsize":10,"axes.titlesize":10,"legend.fontsize":8,
 "pdf.fonttype":42,"ps.fonttype":42,"savefig.bbox":"tight",
 "axes.spines.top":False,"axes.spines.right":False})
SYSTEM_COLOURS={"RC":"#4D6373","CES":"#228B93","CFST":"#B8664B"}
TARGETS=["period_s","peak_drift_ratio","roof_displacement_mm",
         "base_reaction_x_kn","cost_ratio","carbon_ratio","efficiency_index"]
NAMES={"period_s":"Modal period","peak_drift_ratio":"Drift",
       "roof_displacement_mm":"Roof displacement",
       "base_reaction_x_kn":"Base shear",
       "cost_ratio":"Cost ratio","carbon_ratio":"Carbon ratio",
       "efficiency_index":"Efficiency index"}
def save(fig,name):
    fig.savefig(FIG/(name+".pdf"),bbox_inches="tight")
    fig.savefig(FIG/(name+".svg"),bbox_inches="tight")
    plt.close(fig)
def table(df,name,caption,label=None,landscape=False):
    df.to_csv(TAB/(name+".csv"),index=False)
    t=df.to_latex(index=False,escape=True,float_format=lambda x:f"{x:.4g}",
        caption=caption,label=label or "tab:"+name,position="htbp")
    (TAB/(name+".tex")).write_text(t,encoding="utf-8")
    return t
def main():
    src=DATA/"fe_ground_truth_5016.csv"
    if not src.exists():raise SystemExit("BLOCKED: complete verified FE database unavailable")
    df=pd.read_csv(src)
    if len(df)!=5016 or df.case_id.nunique()!=5016:
        raise SystemExit("BLOCKED: inconsistent FE database")
    # Design-grid summary
    fig,axs=plt.subplots(1,3,figsize=(12,3.6),constrained_layout=True)
    syscounts=df.system.value_counts().reindex(["RC","CES","CFST"])
    axs[0].bar(syscounts.index,syscounts.values,
               color=[SYSTEM_COLOURS[s] for s in syscounts.index])
    axs[0].set_ylabel("Configurations")
    axs[0].set_title("(a) Structural system")
    store=df.groupby(["storeys","system"]).size().unstack().fillna(0)
    base=np.zeros(len(store))
    for s in ["RC","CES","CFST"]:
        axs[1].bar(store.index,store[s],bottom=base,label=s,color=SYSTEM_COLOURS[s])
        base+=store[s].to_numpy()
    axs[1].set_xticks([6,8,10,12]);axs[1].set_xlabel("Storeys")
    axs[1].set_title("(b) Design-height distribution")
    place=df.placement.value_counts().reindex(["NONE","FF","FFP","LS","EF","CC"])
    axs[2].bar(place.index,place.values,color="#6089A9")
    axs[2].set_title("(c) Placement categories")
    save(fig,"FigR2_01_Design_Allocation")
    # Group period distributions in actual FE output (not fitted or rounded)
    group=df.groupby(["system","storeys"])
    stat=group.agg(n=("period_s","size"),T_min_s=("period_s","min"),
                   T_median_s=("period_s","median"),T_max_s=("period_s","max"),
                   drift_median=("peak_drift_ratio","median"),
                   roof_mm_median=("roof_displacement_mm","median"),
                   shear_kn_median=("base_reaction_x_kn","median"),
                   applied_base_reaction_error_max_pct=("base_shear_abs_error_x_pct","max")
                  ).reset_index()
    stat["period_range_s"]=stat.apply(
        lambda r:f"{r.T_min_s:.3f}--{r.T_max_s:.3f}",axis=1)
    t=stat[["system","storeys","n","T_min_s","T_median_s","T_max_s",
            "shear_kn_median","applied_base_reaction_error_max_pct"]]
    table(t,"Table_N1_Reanalysed_Modal_Periods",
          "Verified modal periods and equivalent-static base reactions across structural systems.",
          "tab:r2_modal")
    fig,axs=plt.subplots(1,3,figsize=(11.4,3.5),sharey=True,
                          constrained_layout=True)
    for ax,(sys,part) in zip(axs,df.groupby("system")):
        x=np.array(sorted(part.storeys.unique()))
        g=stat.loc[stat.system==sys].set_index("storeys").loc[x]
        med=g.T_median_s.to_numpy()
        lower=med-g.T_min_s.to_numpy()
        upper=g.T_max_s.to_numpy()-med
        ax.errorbar(x,med,yerr=[lower,upper],marker="o",color=SYSTEM_COLOURS[sys],
                    lw=1.5,capsize=3,label="FE modal median and range")
        empirical=.075*(3*x)**.75
        ax.plot(x,empirical,"--",color="#333333",label="Empirical-code period")
        ax.set_title(sys);ax.set_xlabel("Storey count");ax.set_xticks(x)
        ax.grid(alpha=.15)
    axs[0].set_ylabel("Period (s)")
    axs[0].legend(loc="upper left",fontsize=7)
    save(fig,"FigR2_02_Modal_Period_By_System")
    # Frame response comparison
    fig,axs=plt.subplots(1,2,figsize=(10.8,4.0),constrained_layout=True)
    for sys in ["CES","CFST"]:
        sl=df[df.system==sys]
        axs[0].scatter(sl.cost_ratio,sl.drift_reduction_pct,s=6,alpha=.32,
                       color=SYSTEM_COLOURS[sys],label=sys,rasterized=True)
        axs[1].scatter(sl.carbon_ratio,sl.roof_reduction_pct,s=6,alpha=.32,
                       color=SYSTEM_COLOURS[sys],label=sys,rasterized=True)
    axs[0].axhline(0,color="#555555",lw=.8)
    axs[1].axhline(0,color="#555555",lw=.8)
    axs[0].set_xlabel("Material-cost ratio vs matched RC")
    axs[0].set_ylabel("Peak-drift reduction (%)")
    axs[1].set_xlabel("Embodied-carbon ratio vs matched RC")
    axs[1].set_ylabel("Roof-displacement reduction (%)")
    axs[0].legend()
    save(fig,"FigR2_03_Sustainability_Response_Tradeoffs")
    # FE-run accounting.
    manifest=pd.read_csv(ROOT/"02_models"/"full_fe_inputs"/"generated_fe_manifest.csv")
    checks=pd.read_csv(ROOT/"03_results"/"solver_status.csv")
    failures=pd.read_csv(ROOT/"03_results"/"fe_5016_failures.csv")
    if len(checks)!=len(manifest):raise SystemExit("FE-run accounting mismatch")
    account=pd.DataFrame([
        {"Category":"Generated and attempted cases","Count":len(manifest)},
        {"Category":"Verified completed cases","Count":len(df)},
        {"Category":"Rejected or unusable FE runs","Count":len(failures)},
        {"Category":"RC/CES/CFST cases","Count":
         f"{(df.system=='RC').sum()}/{(df.system=='CES').sum()}/{(df.system=='CFST').sum()}"},
        {"Category":"Incomplete structural responses","Count":int(df[TARGETS[:4]].isna().any(axis=1).sum())}
    ])
    table(account,"Table_N2_New_FE_Run_Accounting",
          "Accounting of generated finite-element models and accepted results.",
          "tab:r2_fe_account")
    fig,axs=plt.subplots(2,2,figsize=(10.5,6.3),constrained_layout=True)
    for ax,t in zip(axs.ravel(),TARGETS[:4]):
        for sys in ["RC","CES","CFST"]:
            sl=df[df.system==sys].groupby("storeys")[t].median()
            ax.plot(sl.index,sl.values,marker="o",lw=1.4,
                    label=sys,color=SYSTEM_COLOURS[sys])
        ax.set_title(NAMES[t]);ax.set_xlabel("Storeys");ax.set_xticks([6,8,10,12])
        ax.grid(alpha=.15)
    axs.ravel()[0].legend()
    save(fig,"FigR2_04_Structural_Responses")
    # Main prediction and baseline accuracy
    mainfile=ML/"Table_Main_Seven_Target_Test_Metrics.csv"
    if mainfile.exists():
        res=pd.read_csv(mainfile)
        table(res[["target","r2","rmse","mae","nrmse","nmae","mape_pct"]],
              "Table_N3_Seven_Target_Prediction",
              "Independent hold-out prediction accuracy for each target.",
              "tab:r2_main")
        fig,axs=plt.subplots(1,2,figsize=(11,3.7),constrained_layout=True)
        targets=res.target.to_list()
        xs=np.arange(len(targets))
        axs[0].bar(xs,res.r2,color="#34869A")
        axs[0].set_ylabel(r"$R^2$");axs[0].axhline(0,color="#666",lw=.8)
        axs[1].bar(xs,res.nrmse,color="#CD7D4D")
        axs[1].set_ylabel("Normalized RMSE")
        for ax in axs:
            ax.set_xticks(xs);ax.set_xticklabels(
                [NAMES.get(t,t) for t in targets],rotation=48,ha="right")
        save(fig,"FigR2_05_Test_Accuracy")
    baseline=ML/"Table_Baseline_Seven_Target_Test_Metrics.csv"
    if baseline.exists():
        r=pd.read_csv(baseline)
        agg=r.groupby("method").agg(mean_structural_R2=("r2",
            lambda z:z.iloc[:4].mean()),mean_all_nRMSE=("nrmse","mean")).reset_index()
        table(agg,"Table_N4_Baseline_Comparison",
              "Baseline comparisons evaluated on the same independent test configurations.",
              "tab:r2_baselines")
    ensfile=ML/"test_predictions_ensemble.csv"
    if ensfile.exists():
        q=pd.read_csv(ensfile)
        fig,axs=plt.subplots(2,2,figsize=(9.5,8.1),constrained_layout=True)
        for ax,t in zip(axs.ravel(),TARGETS[:4]):
            y=q["true_"+t];yp=q["pred_"+t]
            ax.scatter(y,yp,s=7,alpha=.32,color="#287E91",rasterized=True)
            lo=min(y.min(),yp.min());hi=max(y.max(),yp.max())
            ax.plot([lo,hi],[lo,hi],"--",lw=1,color="#222")
            ax.set_title(NAMES[t]);ax.set_xlabel("FE");ax.set_ylabel("Predicted")
            ax.grid(alpha=.15)
        save(fig,"FigR2_06_Predicted_Versus_FE")
    cov=ML/"Table_Conformal_Test_Coverage.csv"
    if cov.exists():
        q=pd.read_csv(cov)
        table(q,"Table_N5_Conformal_Coverage",
              "Held-out marginal coverage for the nominal 90 percent split-conformal intervals.",
              "tab:r2_calibration")
        fig,ax=plt.subplots(figsize=(9.2,3.6))
        x=np.arange(len(q))
        ax.bar(x,q.empirical_coverage,color="#5C92A9")
        ax.axhline(.90,ls="--",color="#BA644E",label="Nominal 90%")
        ax.set_ylim(0,1.04);ax.set_ylabel("Empirical coverage")
        ax.set_xticks(x);ax.set_xticklabels([NAMES.get(t,t) for t in q.target],rotation=35,ha="right")
        ax.legend()
        save(fig,"FigR2_07_Conformal_Coverage")
    groups=ML/"Table_Group_Holdouts_Mean_SD.csv"
    if groups.exists():
        g=pd.read_csv(groups)
        # One compact comparison per structural target, arranged by held-out class.
        sort=g.sort_values(["group_dimension","held_out_group","target"])
        table(sort,"Table_N6_Grouped_Holdouts",
              "Average predictive performance across withheld structural groups and repeated seeds.",
              "tab:r2_grouped")
        gg=g[g.target.isin(TARGETS[:4])].copy()
        gg["group"]=gg.group_dimension+":"+gg.held_out_group.astype(str)
        gg["group"]=pd.Categorical(gg.group,
                categories=list(dict.fromkeys(gg.group)),ordered=True)
        pivot=gg.pivot_table(index="target",columns="group",values="r2_mean",observed=False)
        fig,ax=plt.subplots(figsize=(12,3.4))
        im=ax.imshow(pivot.to_numpy(),aspect="auto",cmap="RdYlGn",
                     vmin=-1,vmax=1)
        ax.set_yticks(np.arange(len(pivot)));ax.set_yticklabels(
            [NAMES.get(x,x) for x in pivot.index])
        ax.set_xticks(np.arange(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns,rotation=45,ha="right")
        fig.colorbar(im,ax=ax,label=r"$R^2$")
        save(fig,"FigR2_08_Group_Holdout_R2")
    ab=ML/"Table_Ablation_All_Targets.csv"
    if ab.exists():
        a=pd.read_csv(ab)
        a["variant"]=a.method.str.replace(r"_seed\d+$","",regex=True)
        summ=a.groupby(["variant","target"])[["r2","nrmse","nmae"]].agg(["mean","std"])
        summ.columns=["_".join(x) for x in summ.columns]
        table(summ.reset_index(),"Table_N7_Ablation",
              "Component ablations from independently trained model initializations.",
              "tab:r2_ablation")
    lc=ML/"Figure_Training_Size_Learning_Curves_Data.csv"
    if lc.exists():
        q=pd.read_csv(lc)
        q=q[q.target.isin(TARGETS[:4])]
        fig,ax=plt.subplots(figsize=(7.5,4.3))
        for target,t in q.groupby("target"):
            g=t.groupby("percent").nrmse.agg(["mean","std"])
            ax.errorbar(g.index,g["mean"],yerr=g["std"],marker="o",capsize=3,
                        label=NAMES.get(target,target))
        ax.set_xlabel("Training observations (%)");ax.set_ylabel("Normalized RMSE")
        ax.set_xticks([25,50,75,100]);ax.legend()
        save(fig,"FigR2_09_Training_Size")
    ood=ML/"Table_OOD_Diagnostics.csv"
    if ood.exists():
        o=pd.read_csv(ood)
        table(o,"Table_N8_OOD_Diagnostics",
              "Descriptive domain diagnostics with independently simulated 14-storey cases.",
              "tab:r2_ood")
    # FE-ground-truth Pareto: do not claim unverified surrogate optimization success.
    cand=df[(df.system!="RC") & (df.drift_reduction_pct>=5) &
            (df.cost_ratio<=1.4) & (df.carbon_ratio<=1.25)].copy()
    cand=cand.sort_values(["cost_ratio","carbon_ratio","drift_reduction_pct"],
                          ascending=[True,True,False])
    nondom=[]
    values=cand[["cost_ratio","carbon_ratio","drift_reduction_pct"]].to_numpy()
    for row in values:
        dominated=np.any(np.all(values[:,:2]<=row[:2]+1e-10,axis=1) &
            (values[:,2]>=row[2]-1e-10) &
            (np.any(values[:,:2]<row[:2]-1e-10,axis=1) |
             (values[:,2]>row[2]+1e-10)))
        nondom.append(not dominated)
    cand["fe_pareto"]=nondom
    cand[["case_id","system","storeys","soil","placement",
          "steel_level","replacement_pct","drift_reduction_pct",
          "roof_reduction_pct","cost_ratio","carbon_ratio",
          "fe_pareto"]].to_csv(TAB/"FE_Ground_Truth_Pareto.csv",index=False)
    fig,ax=plt.subplots(figsize=(8.1,4.8))
    ax.scatter(df.cost_ratio,df.drift_reduction_pct,
               s=6,alpha=.1,color="#8997A5",label="All FE configurations",rasterized=True)
    if len(cand):
        ax.scatter(cand.cost_ratio,cand.drift_reduction_pct,s=8,alpha=.26,
                   color="#3F88A6",label="Constrained FE candidates",rasterized=True)
        pareto=cand[cand.fe_pareto]
        ax.scatter(pareto.cost_ratio,pareto.drift_reduction_pct,
                   s=18,color="#BE6846",label="Non-dominated FE cases")
    ax.set_xlabel("Cost ratio vs RC");ax.set_ylabel("Drift reduction (%)")
    ax.axhline(5,ls="--",color="#555",lw=1)
    ax.legend()
    save(fig,"FigR2_10_FE_Pareto")
    # Summary with actual file inventory.
    listing={p.name:p.stat().st_size for p in FIG.glob("*.pdf")}
    (OUT/"publication_figures_manifest.json").write_text(
         json.dumps(listing,indent=2),encoding="utf-8")
    print("FIGURES",len(listing),"TABLES",len(list(TAB.glob('*.tex'))),
          "GROUND_TRUTH_CANDIDATES",len(cand),
          "FE_PARETO",int(sum(nondom)),flush=True)
if __name__=="__main__":main()
