"""Draw the exact MechXAI-Net architecture as original editable vector artwork.

Network dimensions and operations are checked against 04_ml/run_mechxai.py.
Grid fills and sampled network nodes are schematic; no learned values are shown.
"""
from pathlib import Path
from vector_common import Art, C, tensor, vector, dense, grid, blend

OUT = Path(__file__).resolve().parents[1] / 'output'


def feature_slab(a, x, y, w, h, color, layers=4):
    for k in range(layers-1, -1, -1):
        a.rect(x+4*k, y-4*k, w, h, blend(C[color], .88), C[color], .8, z=7+layers-k)
    for i in range(1,6):
        a.line([(x, y+i*h/6),(x+w,y+i*h/6)],blend(C[color],.65),.5,z=13)
    for j in range(1,4):
        a.line([(x+j*w/4,y),(x+j*w/4,y+h)],blend(C[color],.65),.5,z=13)


def main():
    a=Art(760,740)

    # Spatial path. All shapes are per case, with batch dimension suppressed.
    a.panel(10,10,740,346,'a','Spatial branch: storey–column representation','teal',18)
    a.text(94,74,'Structural\ntensor',16,weight='bold')
    a.text(94,105,'13 × 14 × 30',16,color=C['teal'],weight='bold')
    a.text(94,124,'13 feature channels',14.5,color=C['teal'])
    tensor(a,31,151,105,73,layers=4,active=6,rows=14,cols=30,color='teal',depth=6)
    # Row labels identify unused capacity, not feature-plane depth.
    split_y=151+73*8/14
    a.line([(27,151),(23,151),(23,split_y),(27,split_y)],C['muted'],.8)
    a.line([(27,split_y),(23,split_y),(23,224),(27,224)],C['teal'],.8)
    a.text(94,247,'Rows: storeys\nColumns: 30 sites',14.5)
    a.rect(34,294,13,12,C['mask'],C['line'],.4)
    a.text(54,300,'Padded storeys',14.5,ha='left')
    a.rect(34,317,13,12,C['teal_light'],C['teal'],.4)
    a.text(54,323,'6 active storeys shown',14.5,ha='left')

    a.arrow([(158,169),(179,169)],C['teal'])
    a.text(259,74,'Local spatial\nfeatures',16,weight='bold')
    a.text(259,105,'3 × 3 + GELU',14.5,color=C['teal'])
    feature_slab(a,191,138,43,70,'teal')
    feature_slab(a,277,138,43,70,'blue')
    a.arrow([(248,169),(270,169)],C['teal'])
    a.text(214,225,'24 maps',14.5,color=C['teal'],weight='bold')
    a.text(300,225,'40 maps',14.5,color=C['blue'],weight='bold')
    a.text(259,245,'Same padding',14.5)
    a.text(259,264,'40 × 14 × 30',15,color=C['blue'])

    a.arrow([(338,169),(359,169)],C['blue'])
    a.text(447,71,'Storey tokens',16,weight='bold')
    a.text(443,100,'Column mean',14.5,color=C['blue'])
    grid(a,372,125,38,96,r=14,c=4,color='blue')
    a.arrow([(418,169),(449,169)],C['blue'])
    grid(a,459,125,57,96,r=14,c=6,color='purple')
    a.text(443,239,'14 × 40 → 14 × 64',14.5,color=C['purple'])
    a.text(443,261,'Projection + position',14.5)

    a.arrow([(526,169),(551,169)],C['purple'])
    a.text(647,71,'Transformer × 2',16,weight='bold')
    a.rect(561,95,171,168,C['purple_light'],C['purple'],1,rounding=5)
    a.text(647,114,'4 attention heads',15.5,weight='bold')
    for i in range(4):
        a.rect(574+i*37,132,32,28,'white',C['purple'],.9,rounding=3)
        a.text(590+i*37,146,f'H{i+1}',14.5,color=C['purple'])
    a.text(647,177,'Add + norm',14.5)
    a.line([(575,190),(719,190)],blend(C['purple'],.65),.7)
    a.text(647,208,'Feed-forward 128',14.5,weight='bold')
    a.text(647,232,'Add + norm',14.5)
    a.text(647,250,'Key-padding mask',14.5,color=C['purple'])
    # The model output reaches pooling at the right. This route stays outside
    # the Transformer box, separating tokens from the dashed mask bypass.
    a.arrow([(732,178),(741,178),(741,317),(730,317)],C['purple'],1.7,head=9)
    a.rect(563,290,167,48,'white',C['purple'],1.1,rounding=4)
    a.text(647,314,'Masked mean\nover active storeys',14.5,weight='bold')

    # Active-floor mask supplies BOTH attention key padding and final pooling.
    a.line([(136,224),(164,224),(164,281),(548,281)],C['muted'],1.1,'--',z=8)
    a.text(369,299,'Active-floor mask',14.5,color=C['muted'])
    a.arrow([(548,281),(548,250),(559,250)],C['muted'],1.1,'--',head=8)
    a.arrow([(548,281),(548,317),(561,317)],C['muted'],1.1,'--',head=8)
    a.circle(548,281,2,C['muted'],C['muted'],.1)

    # Tabular and spatial representations merge at an explicit concatenation.
    a.panel(10,384,398,161,'b','Global design branch','orange',18)
    a.text(89,440,'24 inputs',15.5,weight='bold',color=C['orange'])
    vector(a,36,461,106,20,8,'orange')
    a.text(88,505,'Scaled numeric +',14.5)
    a.text(88,524,'one-hot categories',14.5)
    a.arrow([(149,471),(173,471)],C['orange'])
    dense(a,187,444,113,52,(4,6,4),'orange')
    a.text(243,514,'24 → 128 → 64',15.5,weight='bold',color=C['orange'])
    a.arrow([(308,471),(331,471)],C['orange'])
    vector(a,338,455,18,32,5,'orange',horizontal=False)
    a.text(366,471,'64',15,color=C['orange'],weight='bold',ha='left')
    a.arrow([(393,471),(432,471)],C['orange'])

    a.panel(420,384,330,161,'c','Fusion and regression','purple',18)
    # Incoming spatial feature route runs in the clear gutter between panels.
    a.arrow([(647,338),(647,368),(414,368),(414,436),(453,436),(453,450)],C['purple'])
    a.text(552,347,'64 spatial features',14.5,color=C['purple'])
    a.circle(453,471,19,'white',C['purple'],1.3)
    a.text(453,470,'∥',21,color=C['purple'],weight='bold')
    a.text(453,507,'Concat.',14.5,color=C['purple'],weight='bold')
    a.text(453,527,'128',14.5,color=C['purple'])
    a.arrow([(475,471),(500,471)],C['purple'])
    dense(a,513,441,181,43,(5,5,4,3),'purple')
    a.text(606,508,'128 → 128 → 64 → 7',15.5,weight='bold',color=C['purple'])

    # Restore output scales before reporting physical/normalized quantities.
    a.arrow([(709,463),(738,463),(738,565),(670,565)],C['purple'])
    a.rect(480,551,190,29,'white',C['purple'],.9,rounding=4)
    a.text(575,565,'Inverse target scaling',14.5)
    a.arrow([(480,565),(200,565),(200,589)],C['teal'])
    a.arrow([(575,580),(575,589)],C['orange'])

    # Named targets replace generic output boxes. Group colors carry meaning.
    a.rect(10,592,421,109,C['teal_light'],C['teal'],.9,rounding=5)
    a.rect(442,592,308,109,C['orange_light'],C['orange'],.9,rounding=5)
    a.text(220,612,'4 finite-element responses',16,weight='bold',color=C['teal'])
    a.text(596,612,'3 derived indicators',16,weight='bold',color=C['orange'])
    targets=[('Modal\nperiod','s'),('Peak\ndrift ratio','–'),('Roof\ndispl.','mm'),('X base\nshear','kN')]
    for i,(name,unit) in enumerate(targets):
        xx=64+i*104
        if i:a.line([(xx-52,637),(xx-52,690)],blend(C['teal'],.65),.7)
        a.text(xx,653,name,14.5,weight='bold')
        a.text(xx,684,unit,14.5,color=C['teal'])
    for i,name in enumerate(['Cost\nratio','Carbon\nratio','Efficiency\nindex']):
        xx=492+i*103
        if i:a.line([(xx-51,637),(xx-51,690)],blend(C['orange'],.65),.7)
        a.text(xx,653,name,14.5,weight='bold')
        a.text(xx,684,'–',14.5,color=C['orange'])
    a.text(380,724,'Five independent models → mean prediction; separate interval calibration',14.5,color=C['muted'])

    print(a.save(OUT,'FigR2_03_Architecture',dpi=600))


if __name__=='__main__':
    main()
