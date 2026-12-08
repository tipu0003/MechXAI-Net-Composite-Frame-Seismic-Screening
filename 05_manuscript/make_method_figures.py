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

# Original vector methodology and architecture drawings.
import shutil
concept_source=ROOT/"05_manuscript"/"conceptual_figures"/"source"
sys.path.insert(0,str(concept_source))
from draw_workflow import draw as draw_overall_workflow
from draw_architecture import main as draw_network_architecture
draw_overall_workflow()
draw_network_architecture()
for stem in ("FigR2_00_Overall_Methodology","FigR2_03_Architecture"):
    for ext in (".pdf",".svg"):
        shutil.copy2(concept_source.parent/"output"/(stem+ext),OUT/(stem+ext))
print("VECTOR_METHOD_FIGURES",len(list(OUT.glob("FigR2_0*.pdf"))))
