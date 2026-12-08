"""Draw the overall methodology as original, data-consistent vector artwork."""
from pathlib import Path
from vector_common import Art,C,section,frame,tensor,vector,blend

OUT=Path(__file__).resolve().parents[1]/'output'

def draw():
    a=Art(770,730)
    a.panel(10,20,230,337,'a','Design space','teal')
    a.panel(265,20,230,337,'b','Numerical analyses','blue',16.5)
    a.panel(520,20,230,337,'c','Grouped data','purple')
    a.panel(10,420,485,284,'d','Representation and learning','teal')
    a.panel(520,420,230,284,'e','Evaluation','purple')

    # (a) A 6-storey, 5 x 6 joint example, with selective composite columns.
    a.text(125,80,'6, 8, 10, 12 storeys',16,weight='bold')
    frame(a,31,98,180,145,n=6,select='lower',line_width=.72)
    a.text(125,282,'20 × 30 m • 30 columns/storey',13.9)
    for xx,kind in [(56,'RC'),(125,'CES'),(194,'CFST')]:
        section(a,xx,316,29,kind)
        a.text(xx,342,kind,14.5,weight='bold')

    # (b) Linear frame equilibrium and independent eigenvalue analysis.
    a.text(380,81,'STAAD.Pro',18,weight='bold',color=C['blue'])
    x0,y0=302,112
    for i in range(4):a.line([(x0+i*24,y0),(x0+i*24,y0+96)],C['blue'],1.6)
    for k in range(7):a.line([(x0,y0+k*16),(x0+72,y0+k*16)],C['blue'],1.1)
    for i in range(4):
        xx=x0+i*24
        a.line([(xx-6,y0+98),(xx+6,y0+98)],C['blue'],1.3)
        for off in (-4,0,4):
            a.line([(xx+off,y0+99),(xx+off-3,y0+104)],C['blue'],.8)
    for k in range(1,7):
        yy=y0+96-k*16
        a.arrow([(x0-8-2.5*k,yy),(x0-2,yy)],C['orange'],1.4,head=7)
    a.text(434,134,r'$T_1=1/f_1$',17,color=C['blue'])
    a.text(434,180,r'$Q_x,\ Q_z$',18,color=C['orange'])
    a.text(380,230,'Modal + X/Z static',15.5,weight='bold')
    a.rect(280,247,200,41,C['blue_light'],C['blue'],.75,rounding=4)
    a.text(380,259,'4 FE responses',15,weight='bold',color=C['blue'])
    a.text(380,278,'Period • drift • roof • shear',13.6)
    a.rect(280,302,200,41,C['orange_light'],C['orange'],.75,rounding=4)
    a.text(380,314,'3 derived indicators',15,weight='bold',color=C['orange'])
    a.text(380,333,'Cost • carbon • efficiency',13.6)

    # (c) Schematic paired descriptor/target record; exact partition counts.
    a.text(635,83,'5,016 case records',18,weight='bold')
    a.text(586,111,'Inputs x',14.5,color=C['teal'],weight='bold')
    a.text(686,111,'Targets y',14.5,color=C['blue'],weight='bold')
    for rr in range(5):
        for cc in range(8):
            a.rect(539+cc*24,125+rr*10,24,10,
                   blend(C['teal'] if cc<4 else C['blue'],.88 if rr%2 else .94),C['line'],.35)
    a.line([(635,125),(635,175)],C['ink'],.9)
    a.text(635,197,'2,520 physical groups',14.5)
    for xx,yy,num,lab,col in [(535,219,'3,159','Fitting','teal'),(640,219,'352','Stopping','teal'),
                              (535,285,'752','Calibration','orange'),(640,285,'753','Test','purple')]:
        a.rect(xx,yy,94,52,C[col+'_light'],C[col],.8,rounding=4)
        a.text(xx+47,yy+18,num,19,weight='bold',color=C[col])
        a.text(xx+47,yy+39,lab,13.8)

    a.arrow([(241,176),(263,176)],C['ink'],1.9,head=10)
    a.arrow([(496,176),(518,176)],C['ink'],1.9,head=10)
    # Separate descriptor and target paths prevent suggesting target leakage.
    a.arrow([(125,358),(125,418)],C['teal'],1.9,head=11)
    a.text(125,386,'Design inputs',14.5,color=C['teal'],bbox={'facecolor':'white','edgecolor':'none','pad':2})
    a.arrow([(520,245),(507,245),(507,389),(322,389),(322,419)],C['blue'],1.7,ls='--',head=9)
    a.text(395,388,'Fit + stopping only',14.3,color=C['blue'],bbox={'facecolor':'white','edgecolor':'none','pad':2})
    a.arrow([(635,358),(635,418)],C['purple'],1.9,head=11)
    a.text(635,385,'Calibration / test',14.5,color=C['purple'],bbox={'facecolor':'white','edgecolor':'none','pad':2})

    # (d) A recognisable tensor, a second global input, and dual-branch fusion.
    tensor(a,29,493,92,69,active=6,layers=4,depth=5)
    a.text(75,580,'13 × 14 × 30',15,weight='bold',color=C['teal'])
    a.text(75,471,'Structural map',14.4)
    vector(a,29,610,92,18,n=8,color='orange')
    a.text(75,647,'Tabular design',14.4)
    a.rect(171,507,150,42,C['teal_light'],C['teal'],.9,rounding=4)
    a.text(246,521,'CNN + attention',14.3,weight='bold')
    a.text(246,538,'Spatial encoder',13.6,color=C['muted'])
    a.rect(171,595,150,42,C['orange_light'],C['orange'],.9,rounding=4)
    a.text(246,616,'Tabular encoder',14.5,weight='bold')
    a.arrow([(138,528),(168,528)],C['teal'],1.7)
    a.arrow([(124,619),(168,619)],C['orange'],1.7)
    a.circle(359,574,18,C['blue_light'],C['blue'],1.1)
    a.text(359,573,'‖',20,weight='bold',color=C['blue'])
    a.text(359,606,'Fusion',13.8)
    a.arrow([(323,528),(359,528),(359,554)],C['teal'],1.7)
    a.arrow([(323,616),(339,616),(339,574)],C['orange'],1.7)
    vector(a,421,541,24,66,n=7,color='blue',horizontal=False)
    a.arrow([(379,574),(416,574)],C['blue'],1.7)
    a.text(435,627,'7 targets',14.3,weight='bold')
    for xx in [183,204,225,246,267]:a.circle(xx,669,5.7,'white',C['teal'],1.3)
    a.arrow([(279,669),(479,669),(479,588)],C['teal'],1.5,head=8)
    a.text(382,690,'Arithmetic mean',14.1,color=C['muted'])
    a.text(225,691,'Five fitted models',13.8,color=C['muted'])
    a.circle(479,574,12,C['blue_light'],C['blue'],1.0)
    a.text(479,574,r'$\mu$',16,weight='bold',color=C['blue'])
    a.arrow([(447,574),(465,574)],C['blue'],1.7,head=8)
    a.arrow([(493,574),(518,574)],C['blue'],1.8,head=10)
    a.text(502,551,r'$\overline{\hat{y}}$',18,weight='bold',color=C['blue'])

    # (e) Icons encode methods, not invented measurements.
    xx,tx=548,576
    # Calibration intervals.
    for dy,length in [(-9,28),(0,35),(9,23)]:
        a.line([(xx-length/2,487+dy),(xx+length/2,487+dy)],C['purple'],1.4)
        a.circle(xx,487+dy,2.4,C['purple'],C['purple'],.5)
    a.text(tx,487,'90% nominal\nprediction intervals',14.4,ha='left')
    # Held-out classes: one distinct member in an ordered group.
    for j in range(4):
        a.rect(532+j*9,522,6,23,C['purple'] if j==2 else C['purple_light'],C['purple'],.7)
    a.text(tx,533,'Storey / soil /\nplacement hold-outs',14.4,ha='left')
    # Fourteen levels of the independent challenge.
    a.rect(538,557,22,39,'white',C['blue'],.8)
    for j in range(1,14):a.line([(538,557+39*j/14),(560,557+39*j/14)],C['blue'],.6)
    a.text(tx,580,'14-storey challenge\n250 FE cases',14.4,ha='left')
    # Gradient-input map symbol (no empirical heatmap implied).
    for rr in range(3):
        for cc in range(4):a.rect(532+cc*8,614+rr*7,7,6,blend(C['teal'],.65+.08*rr),C['teal'],.3)
    a.text(tx,626,'Gradient × input\nmodel sensitivity',14.4,ha='left')
    # Explicit connection from data to FE-based candidate screening.
    a.arrow([(749,336),(756,336),(756,675),(748,675)],C['orange'],1.3,ls='--',head=8)
    a.text(743,386,'FE data',13.5,color=C['orange'],rotation=90)
    for px,py in [(534,676),(545,665),(558,671)]:a.circle(px,py,3.4,'white',C['orange'],1.2)
    a.line([(534,676),(545,665),(558,671)],C['orange'],1.0)
    a.text(tx,673,'FE Pareto screening\ncost / carbon / drift',14.4,ha='left')
    a.text(380,720,'Regular frames • linear elastic • fixed base • rigid diaphragms',14.2,color=C['muted'])
    return a.save(OUT,'FigR2_00_Overall_Methodology')

if __name__=='__main__': print(draw())
