"""Group-conditional observed coverage for seven FE outputs on the random test set.
Uses the exact 752-case independent calibration residual quantile per target.
"""
import math,sys,json
from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
ML=ROOT/"04_ml"
DATA=ROOT/"03_results"/"publication_dataset"
FIG=ROOT/"05_manuscript"/"figures"
FIG.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ML))
import run_mechxai as net
def main():
    cal=pd.read_csv(ML/"calibration_predictions.csv")
    test=pd.read_csv(ML/"test_predictions_ensemble.csv")
    descriptors=pd.read_csv(DATA/"fe_ground_truth_5016.csv")[
       ["case_id","storeys","soil","system"]]
    test=test.merge(descriptors,on="case_id",how="left",validate="one_to_one")
    if test.storeys.isna().any():raise RuntimeError("Test case descriptors missing")
    n=len(cal)
    qidx=int(math.ceil((n+1)*.9))-1
    rows=[]
    for target in net.TARGS:
        resid=np.abs(cal["true_"+target]-cal["pred_"+target]).to_numpy(float)
        q=np.sort(resid)[qidx]
        for typ in ("storeys","soil"):
            for level,g in test.groupby(typ):
                inside=(g["true_"+target].values>=g["pred_"+target].values-q)&(
                    g["true_"+target].values<=g["pred_"+target].values+q)
                rows.append({"group_type":typ,"group":str(level),
                             "target":target,"n":len(g),
                             "nominal":0.9,"empirical":float(inside.mean()),
                             "half_width":q})
    out=pd.DataFrame(rows)
    out.to_csv(ML/"Table_Conditional_Test_Coverage.csv",index=False)
    order=[("storeys",str(x)) for x in (6,8,10,12)]+[("soil",s) for s in ("SM","SS")]
    fig,ax=plt.subplots(figsize=(11.1,4.1))
    values=np.array([[
        out[(out.group_type==typ)&(out.group==group)&
            (out.target==target)].empirical.iloc[0] for target in net.TARGS]
        for typ,group in order])
    im=ax.imshow(values,aspect="auto",vmin=.65,vmax=1,cmap="RdYlGn")
    ax.set_xticks(range(7))
    ax.set_xticklabels([x.replace("_"," ") for x in net.TARGS],rotation=35,ha="right")
    ax.set_yticks(range(6))
    ax.set_yticklabels([f"{a}: {b}" for a,b in order])
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j,i,f"{values[i,j]:.2f}",ha="center",va="center",
                    fontsize=7.5)
    fig.colorbar(im,ax=ax,label="Observed interval coverage")
    fig.savefig(FIG/"FigR2_13_Conditional_Coverage.pdf",bbox_inches="tight")
    fig.savefig(FIG/"FigR2_13_Conditional_Coverage.svg",bbox_inches="tight")
    plt.close(fig)
    print("GROUP_COVERAGE",len(rows),"MIN",out.empirical.min(),
          "MAX",out.empirical.max(),flush=True)
if __name__=="__main__":main()
