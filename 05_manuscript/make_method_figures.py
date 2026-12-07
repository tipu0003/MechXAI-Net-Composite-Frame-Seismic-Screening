"""Vector methodology diagrams derived from the actual case generator and network."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from mpl_toolkits.mplot3d.art3d import Line3DCollection
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"02_models"))
import generate_full_fe as fe
OUT=ROOT/"05_manuscript"/"figures";OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"font.family":"DejaVu Sans"})
def save(fig,name):
    fig.savefig(OUT/(name+".pdf"),bbox_inches="tight")
    fig.savefig(OUT/(name+".svg"),bbox_inches="tight")
    plt.close(fig)
def box(ax,x,y,w,h,title,subtitle,color="#EDF5F7"):
    p=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.015,rounding_size=0.03",
                     lw=1,edgecolor="#49697A",facecolor=color)
    ax.add_patch(p)
    ax.text(x+w/2,y+h*.66,title,ha="center",va="center",fontweight="bold",fontsize=9)
    ax.text(x+w/2,y+h*.28,subtitle,ha="center",va="center",fontsize=7.1)
def arrow(ax,x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=13,
                 lw=1.35,color="#517481"))
fig,ax=plt.subplots(figsize=(13,4.7))
ax.set(xlim=(0,13.2),ylim=(0,4.6));ax.axis("off")
box(ax,.15,2.65,2.5,1.2,"Structural design grid",
    "5,016 regular RC/CES/CFST layouts")
box(ax,3.15,2.65,2.5,1.2,"STAAD.Pro finite elements",
    "Modal + two lateral static cases")
box(ax,6.15,2.65,2.5,1.2,"Verified FE outputs",
    "Period, drift, roof and shear")
box(ax,9.15,2.65,3.25,1.2,"Case-level response dataset",
    "Matched cost, carbon and efficiency")
box(ax,1.15,.65,3.1,1.1,"Mechanism-aware tensor",
    "13 channels x 14 floors x 30 columns")
box(ax,4.85,.65,3.1,1.1,"CNN--Transformer--tabular",
    "Seven-target ensemble, five seeds")
box(ax,8.55,.65,3.6,1.1,"Independent validation",
    "Grouped hold-outs, 90% intervals, OOD")
for i in range(3): arrow(ax,2.67+3*i,3.25,3.11+3*i,3.25)
arrow(ax,10.75,2.65,10.75,2.06);arrow(ax,10.75,2.06,2.70,2.06)
arrow(ax,2.70,2.06,2.70,1.79)
arrow(ax,4.3,1.2,4.82,1.2);arrow(ax,8.0,1.2,8.52,1.2)
ax.text(6.4,.15,"All results originate from archived solver inputs, parsed outputs and disjoint case identifiers.",
        ha="center",fontsize=7.5,color="#536C77")
save(fig,"FigR2_00_Overall_Methodology")

def build_model(storeys=6,system="CFST",placement="LS",replacement=50):
    comps=fe.placement_mask(storeys,placement,replacement)
    col_segments=[];col_colors=[]; beam_segments=[]
    for k in range(1,storeys+1):
        for i in range(5):
            for j in range(6):
                x=i*5;z=j*6
                col_segments.append([(x,z,(k-1)*3),(x,z,k*3)])
                col_colors.append("#BA5C44" if (k,i,j) in comps else "#7DA5BF")
        for i in range(4):
            for j in range(6):
                beam_segments.append([(i*5,j*6,k*3),((i+1)*5,j*6,k*3)])
        for i in range(5):
            for j in range(5):
                beam_segments.append([(i*5,j*6,k*3),(i*5,(j+1)*6,k*3)])
    return col_segments,col_colors,beam_segments
fig=plt.figure(figsize=(9.3,6.2));ax=fig.add_subplot(111,projection="3d")
c,colors,b=build_model()
ax.add_collection3d(Line3DCollection(b,colors="#A3ADB4",linewidths=.55))
ax.add_collection3d(Line3DCollection(c,colors=colors,linewidths=1.1))
ax.set(xlim=(0,20),ylim=(0,30),zlim=(0,18))
ax.set_box_aspect([20,30,23])
ax.set_xlabel("20 m (X)");ax.set_ylabel("30 m (Z)");ax.set_zlabel("18 m height")
ax.view_init(elev=24,azim=-60)
ax.set_title("Six-storey regular frame: lower-storey composite intervention")
ax.plot([],[],[],color="#BA5C44",label="Composite columns")
ax.plot([],[],[],color="#7DA5BF",label="RC columns")
ax.legend(loc="upper left")
save(fig,"FigR2_01_Representative_Frame")
fig,axs=plt.subplots(2,2,figsize=(10.5,5.6),constrained_layout=True)
for ax,(label,placement) in zip(axs.ravel(),[("FFP","FFP"),("LS","LS"),("EF","EF"),("CC","CC")]):
    mask=np.zeros((6,30),dtype=float)
    for k,i,j in fe.placement_mask(6,placement,50):
        mask[k-1,i*6+j]=1
    ax.imshow(mask,aspect="auto",origin="lower",vmin=0,vmax=1,cmap="coolwarm")
    ax.set_title(f"{label}: 50% composite")
    ax.set_xlabel("Column location (1--30)");ax.set_ylabel("Storey level")
    ax.set_yticks([0,1,2,3,4,5],[1,2,3,4,5,6])
    ax.set_xticks([0,5,11,17,23,29],[1,6,12,18,24,30])
fig.suptitle("Composite-column placement masks used in the parametric design")
save(fig,"FigR2_02_Placement_Masks")
fig,ax=plt.subplots(figsize=(12.4,4.5));ax.set(xlim=(0,12.2),ylim=(0,4.2));ax.axis("off")
box(ax,.25,2.45,2.7,1.05,"13-channel structural map",
        "14 floor positions x 30 columns")
box(ax,3.55,2.45,2.3,1.05,"Convolution blocks",
        "13 to 24 to 40 maps; 3x3")
box(ax,6.45,2.45,2.4,1.05,"Storey attention",
        "64-wide, 2 layers, 4 heads")
box(ax,.25,.65,2.7,1.05,"Tabular input",
        "Scaled design and quantities")
box(ax,3.55,.65,2.3,1.05,"Tabular encoder",
        "128 to 64 units")
box(ax,9.45,1.45,2.5,1.05,"Fusion and outputs",
        "128 to 64 to 7 responses")
arrow(ax,2.98,2.97,3.52,2.97);arrow(ax,5.90,2.97,6.42,2.97)
arrow(ax,2.98,1.17,3.52,1.17)
arrow(ax,8.90,2.97,9.47,2.01);arrow(ax,5.90,1.17,9.45,1.88)
ax.text(10.72,.5,"Five independent initializations; separate calibration",
        ha="center",fontsize=7.6)
save(fig,"FigR2_03_Architecture")
print("VECTOR_METHOD_FIGURES",len(list(OUT.glob("FigR2_0*.pdf"))))
