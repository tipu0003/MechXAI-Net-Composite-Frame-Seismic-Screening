"""Original vector artwork for the MechXAI-Net conceptual figures.

All illustrations are schematic. No inferred experimental data are plotted.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, Circle, FancyArrowPatch
from matplotlib.path import Path as MPath
from matplotlib.colors import to_rgb

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':15,
                     'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                     'mathtext.fontset':'dejavusans','savefig.facecolor':'white'})
C={'ink':'#203244','muted':'#526475','line':'#BFCBD4','grid':'#DCE4E9',
   'teal':'#087F82','teal_light':'#E6F3F2','blue':'#2D628C','blue_light':'#EAF1F8',
   'orange':'#BD672D','orange_light':'#FAEEE3','purple':'#76539C','purple_light':'#F1ECF6',
   'grey':'#F4F6F8','mask':'#D5DDE3','white':'#FFFFFF'}

class Art:
    def __init__(self,w,h):
        self.w,self.h=w,h
        self.fig=plt.figure(figsize=(w/72,h/72),facecolor='white')
        self.ax=self.fig.add_axes([0,0,1,1]); self.ax.set_xlim(0,w); self.ax.set_ylim(h,0)
        self.ax.set_aspect('equal'); self.ax.axis('off'); self.texts=[]
    def text(self,x,y,s,size=15,color=None,weight='normal',ha='center',va='center',**kw):
        t=self.ax.text(x,y,s,fontsize=size,color=color or C['ink'],fontweight=weight,
                       ha=ha,va=va,linespacing=1.25,zorder=20,**kw)
        self.texts.append(t); return t
    def rect(self,x,y,w,h,fill='white',edge=None,lw=1,rounding=0,z=2,**kw):
        if rounding:
            p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={rounding}',
                            facecolor=fill,edgecolor=edge or C['line'],linewidth=lw,zorder=z,**kw)
        else:p=Rectangle((x,y),w,h,facecolor=fill,edgecolor=edge or C['line'],linewidth=lw,zorder=z,**kw)
        self.ax.add_patch(p);return p
    def line(self,pts,color=None,lw=1.5,ls='-',z=4):
        self.ax.plot([p[0] for p in pts],[p[1] for p in pts],color=color or C['line'],lw=lw,ls=ls,zorder=z,solid_capstyle='round')
    def arrow(self,pts,color=None,lw=1.7,ls='-',head=10,z=9):
        p=MPath(pts,[MPath.MOVETO]+[MPath.LINETO]*(len(pts)-1))
        patch=FancyArrowPatch(path=p,arrowstyle='-|>',mutation_scale=head,
                              color=color or C['ink'],lw=lw,linestyle=ls,zorder=z)
        self.ax.add_patch(patch);return patch
    def circle(self,x,y,r,fill='white',edge=None,lw=1.2,z=6):
        p=Circle((x,y),r,facecolor=fill,edgecolor=edge or C['line'],lw=lw,zorder=z);self.ax.add_patch(p);return p
    def polygon(self,pts,fill,edge=None,lw=1,z=5):
        p=Polygon(pts,closed=True,facecolor=fill,edgecolor=edge or C['line'],lw=lw,zorder=z);self.ax.add_patch(p);return p
    def panel(self,x,y,w,h,letter,title,color='teal',title_size=17):
        # A quiet boundary groups related scientific objects without making every object a box.
        self.rect(x,y,w,h,'white',C['line'],.9,rounding=6,z=0)
        self.circle(x+18,y+20,11,C[color],C[color],0)
        self.text(x+18,y+20,letter,14,'white','bold')
        self.text(x+37,y+20,title,title_size,weight='bold',ha='left')
        self.line([(x+12,y+39),(x+w-12,y+39)],C[color],1.5)
    def save(self,directory,stem,dpi=600):
        d=Path(directory);d.mkdir(parents=True,exist_ok=True)
        self.fig.savefig(d/(stem+'.pdf'),metadata={'Title':stem,'Author':'MechXAI-Net research figures','Subject':'Original schematic scientific illustration'})
        self.fig.savefig(d/(stem+'.svg'),metadata={'Title':stem})
        self.fig.savefig(d/(stem+'.png'),dpi=dpi)
        self.fig.savefig(d/(stem+'_preview.png'),dpi=150)
        self.fig.canvas.draw()
        renderer=self.fig.canvas.get_renderer(); outside=[]
        bbox=self.fig.bbox
        for t in self.texts:
            b=t.get_window_extent(renderer=renderer)
            if b.x0 < bbox.x0-1 or b.y0 < bbox.y0-1 or b.x1>bbox.x1+1 or b.y1>bbox.y1+1:
                outside.append(t.get_text())
        if outside: raise ValueError('Text outside canvas: '+repr(outside))
        return d/(stem+'.pdf')

def blend(color,f=.7):
    r=np.array(to_rgb(color));return tuple(f*np.ones(3)+(1-f)*r)

def section(a,cx,cy,size,kind,color=None):
    """RC, idealized CES I-core, and square CFST section schematics."""
    x,y=cx-size/2,cy-size/2; steel=color or C['orange']
    a.rect(x,y,size,size,'#E6E9EC',C['ink'],1.0)
    if kind=='RC':
        a.rect(x+size*.16,y+size*.16,size*.68,size*.68,'none',C['blue'],.8)
        for px in [.22,.78]:
            for py in [.22,.78]:a.circle(x+size*px,y+size*py,size*.055,C['blue'],C['blue'],.4)
    elif kind=='CES':
        a.rect(x+size*.24,y+size*.20,size*.52,size*.13,steel,steel,.5)
        a.rect(x+size*.44,y+size*.20,size*.12,size*.60,steel,steel,.5)
        a.rect(x+size*.24,y+size*.67,size*.52,size*.13,steel,steel,.5)
    elif kind=='CFST':
        a.rect(x,y,size,size,steel,steel,.8)
        a.rect(x+size*.12,y+size*.12,size*.76,size*.76,'#E6E9EC',C['ink'],.5)

def frame(a,x,y,w,h,n=6,select='perimeter',line_width=.7):
    """Exact 5 x 6 joint grid per floor; isometric drawing, 6-storey example."""
    bx=np.array([w*.13,-w*.065]); bz=np.array([w*.095,w*.036]); bh=np.array([0,-h*.118])
    # x,y is bottom front-left joint. Coordinates are adjusted to drawing extents.
    origin=np.array([x,y+h])
    def p(i,j,s):return origin+i*bx+j*bz+s*bh
    def comp(i,j,s):return (select=='perimeter' and (i in(0,4) or j in(0,5))) or (select=='lower' and s<=n/2)
    for s in range(n+1):
        for i in range(5):
            for j in range(6):
                if i<4:a.line([p(i,j,s),p(i+1,j,s)],'#A6B7C5',line_width,z=3)
                if j<5:a.line([p(i,j,s),p(i,j+1,s)],'#A6B7C5',line_width,z=3)
    for i in range(4,-1,-1):
        for j in range(6):
            for s in range(1,n+1):
                a.line([p(i,j,s-1),p(i,j,s)],C['orange'] if comp(i,j,s) else C['blue'],line_width*1.8,z=4)
            p0=p(i,j,0)
            a.line([(p0[0]-2,p0[1]+1),(p0[0]+2,p0[1]+1)],C['ink'],line_width,z=5)
    return p

def tensor(a,x,y,w,h,layers=4,active=6,rows=14,cols=30,color='teal',depth=7):
    """Storeys are rows and column positions are columns; depth denotes channels."""
    for k in range(layers-1,-1,-1):
        xx,yy=x+k*depth,y-k*depth
        a.rect(xx,yy,w,h,blend(C[color],.90),C[color],.8,z=5+layers-k)
        if k==0:
            for rr in range(rows):
                is_active=rr>=rows-active
                a.rect(xx,yy+rr*h/rows,w,h/rows,C[color+'_light'] if is_active else '#F0F2F4',C['grid'],.25,z=11)
                # Exact lower-half replacement schematic in the active six-storey example.
                if is_active and rr>=rows-active/2:
                    a.rect(xx,yy+rr*h/rows,w,h/rows,blend(C[color],.70),C['grid'],.25,z=12)
            for cc in range(cols+1):a.line([(xx+cc*w/cols,yy),(xx+cc*w/cols,yy+h)],C['grid'],.25,z=13)
            a.rect(xx,yy,w,h,'none',C[color],.8,z=14)

def vector(a,x,y,w,h,n=8,color='teal',horizontal=True):
    for i in range(n):
        if horizontal:a.rect(x+i*w/n,y,w/n,h,blend(C[color],.76+(i%3)*.06),C[color],.7,z=5)
        else:a.rect(x,y+i*h/n,w,h/n,blend(C[color],.76+(i%3)*.06),C[color],.7,z=5)

def dense(a,x,y,w,h,counts=(4,6,4),color='orange'):
    cols=[]
    for i,n in enumerate(counts):
        xx=x+(w/(len(counts)-1))*i; yy=np.linspace(y+(h-h*n/max(counts))/2,y+h-(h-h*n/max(counts))/2,n)
        cols.append([(xx,yi) for yi in yy])
    for left,right in zip(cols[:-1],cols[1:]):
        for p in left:
            for q in right:a.line([p,q],blend(C[color],.65),.55,z=2)
    for col in cols:
        for xx,yy in col:a.circle(xx,yy,4.3,'white',C[color],1,z=6)

def grid(a,x,y,w,h,r=6,c=6,color='teal',masked=0):
    for i in range(r):
        for j in range(c):
            a.rect(x+j*w/c,y+i*h/r,w/c,h/r,'#F0F2F4' if i<masked else blend(C[color],.77+(j%3)*.04),C['grid'],.35,z=5)
    a.rect(x,y,w,h,'none',C[color],.8,z=7)
