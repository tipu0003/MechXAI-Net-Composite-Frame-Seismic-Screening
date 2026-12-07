"""Target-wise gradient-input attribution for the trained network.
Attributions describe the fitted model. They do not prove structural causality.
"""
from __future__ import annotations
import json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"04_ml"))
import run_mechxai as ml
DATA=ROOT/"03_results"/"publication_dataset"
OUT=ROOT/"04_ml"
FIG=ROOT/"05_manuscript"/"figures"
FIG.mkdir(parents=True,exist_ok=True)
FEATURE_CHANNELS=["Active-floor mask","Composite presence","RC","CES","CFST",
                  "Steel level","Concrete grade","Steel grade",
                  "Relative flexural stiffness","Normalized floor",
                  "Exterior","Corner","Soft soil"]
def main():
    df=pd.read_csv(DATA/"fe_ground_truth_5016.csv",keep_default_na=False)
    idx=ml.partitions(df)
    prepared=ml.Prepared(df,idx["fit"])
    saved=OUT/"MechXAI_full_seed_42.pt"
    if not saved.exists():raise SystemExit("Missing checkpoint")
    state=torch.load(saved,map_location=ml.DEVICE,weights_only=True)
    net=ml.DualInputNet(prepared.tab.shape[1]).to(ml.DEVICE)
    net.load_state_dict(state["weights"])
    net.eval()
    names=list(ml.NUM)+list(prepared.cat_enc.get_feature_names_out(ml.CAT))
    ids=np.random.default_rng(42).choice(idx["test"],size=100,replace=False)
    tensor_maps=[];tabs=[]
    records=[]
    for target in range(7):
        spatial=np.zeros((14,30),float)
        tab_tot=np.zeros(len(names),float)
        ch_tot=np.zeros(13,float)
        n=0
        for batch in np.array_split(ids,20):
            xt=prepared.xcuda[batch].detach().clone().requires_grad_(True)
            xtab=prepared.tcuda[batch].detach().clone().requires_grad_(True)
            net.zero_grad(set_to_none=True)
            raw=net(xt,xtab)[:,target].sum()
            grad_xt,grad_tab=torch.autograd.grad(raw,(xt,xtab),retain_graph=False)
            attribution=(grad_xt*xt).detach().abs().cpu().numpy()
            tab_attr=(grad_tab*xtab).detach().abs().cpu().numpy()
            spatial+=attribution.sum(axis=(0,1))
            ch_tot+=attribution.sum(axis=(0,2,3))
            tab_tot+=tab_attr.sum(axis=0)
            n+=len(batch)
        spatial/=n;tab_tot/=n;ch_tot/=n
        tensor_maps.append(spatial);tabs.append(tab_tot)
        for k in range(14):
            for p in range(30):
                records.append({"target":ml.TARGS[target],"floor":k+1,
                                "column_position":p+1,"absolute_attribution":spatial[k,p]})
        print("EXPLANATION",ml.TARGS[target],
              "top_tab_feature",names[int(np.argmax(tab_tot))],flush=True)
    pd.DataFrame(records).to_csv(OUT/"Tensor_Attribution_Per_Target.csv",index=False)
    pd.DataFrame(tabs,columns=names,index=ml.TARGS).to_csv(
        OUT/"Global_Tabular_Attributions.csv")
    pd.DataFrame({"channel":FEATURE_CHANNELS,
                  "absolute_gradient_input":ch_tot}).to_csv(
        OUT/"Tensor_Channels_Last_Target.csv",index=False)
    for j,target in enumerate(ml.TARGS[:4]):
        fig,ax=plt.subplots(figsize=(8.6,4.2))
        heat=tensor_maps[j][:12].copy()
        im=ax.imshow(heat,aspect="auto",origin="lower",cmap="viridis")
        ax.set_xlabel("Column-grid position (1--30)")
        ax.set_ylabel("Storey level")
        ax.set_title("Target: "+target.replace("_"," "))
        ax.set_xticks([0,4,9,14,19,24,29],[1,5,10,15,20,25,30])
        ax.set_yticks([0,2,4,6,8,10,11],[1,3,5,7,9,11,12])
        fig.colorbar(im,ax=ax,label="Mean absolute gradient-input attribution")
        fig.savefig(FIG/f"FigR2_11_Attribution_{target}.pdf",bbox_inches="tight")
        plt.close(fig)
    ranks=np.argsort(-tabs[1])[:14][::-1]
    fig,ax=plt.subplots(figsize=(9.5,5))
    ax.barh(np.array(names)[ranks],tabs[1][ranks],color="#4d8d9d")
    ax.set_xlabel("Mean absolute attribution (standardized drift prediction)")
    ax.set_title("Tabular inputs: drift response")
    fig.savefig(FIG/"FigR2_12_Tabular_Attribution.pdf",bbox_inches="tight")
    plt.close(fig)
    (OUT/"attribution_protocol.json").write_text(json.dumps({
       "method":"gradient times input",
       "sample":"100 independent test cases, seed=42",
       "model":"Full MechXAI seed 42",
       "limitation":"Descriptive sensitivity of fitted model, not a causal FE effect."
    },indent=2),encoding="utf-8")
if __name__=="__main__":main()
