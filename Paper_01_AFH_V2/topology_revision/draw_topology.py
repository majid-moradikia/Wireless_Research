from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse, Circle, PathPatch
from matplotlib.path import Path as MPath
from matplotlib import rcParams
rcParams.update({'font.family':'DejaVu Sans','font.size':8,'mathtext.fontset':'dejavusans','pdf.fonttype':42,'ps.fonttype':42})
out=Path(__file__).parent
W,H=3.46,1.76
fig=plt.figure(figsize=(W,H),facecolor='white')
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(0,H); ax.axis('off')
ink='#273C50'; blue='#226699'; teal='#087F72'; orange='#B45E28'; purple='#7653A0'; grey='#D7E0E7'; paper='#F8FAFC'
def rr(x,y,w,h,edge,face,rad=.045,lw=1.0,z=2):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={rad}',facecolor=face,edgecolor=edge,linewidth=lw,zorder=z))
def line(xs,ys,color=ink,lw=1.0,ls='-',z=3):
    ax.plot(xs,ys,color=color,linewidth=lw,linestyle=ls,solid_capstyle='round',dash_capstyle='round',zorder=z)
def arrow(a,b,color,lw=1.15,ls='-',z=4):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8.0,color=color,linewidth=lw,linestyle=ls,shrinkA=0,shrinkB=0,zorder=z))
def txt(x,y,s,color=ink,ha='center',size=8.0,weight='normal',z=5,**kw):
    ax.text(x,y,s,color=color,ha=ha,va='center',fontsize=size,fontweight=weight,zorder=z,**kw)
dash=(0,(3.1,2.4))
# Smartphone silhouette, screen, speaker and distinct internal radios.
rr(.07,.18,1.10,1.19,ink,'#FFFFFF',rad=.12,lw=1.45)
rr(.125,.235,.99,1.075,'#BAC6D0','#F7F9FB',rad=.074,lw=.65)
line([.49,.75],[1.332,1.332],ink,.95,z=4)
line([.49,.75],[.202,.202],'#8293A2',.8,z=4)
rr(.19,.995,.86,.275,'#9479AF','#F1ECF8',rad=.035,lw=.85)
txt(.62,1.133,'Wi-Fi $Y(t)$',color='#5B3C7E',size=8.05,weight='medium')
rr(.19,.37,.86,.40,'#6F9ABC','#EAF3F9',rad=.036,lw=.85)
txt(.62,.57,'Bluetooth',color=ink,size=7.75,weight='medium')
# Local leakage/desense in phone, vertical line.
arrow((.29,.995),(.29,.77),purple,lw=1.10,ls=dash)
txt(.37,.884,'Leakage +\ndesensitization',color='#64458D',ha='left',size=6.85,linespacing=1.12)
txt(.62,.086,'Smartphone',size=8.05,weight='medium')
# Earbud silhouette: earpiece and connected stem, facing the phone.
verts=[(2.78,.99),(2.91,1.058),(3.15,1.02),(3.22,.90),
       (3.29,.80),(3.27,.68),(3.18,.60),
       (3.18,.32),(3.18,.255),(3.12,.225),
       (3.065,.225),(3.00,.255),(3.00,.32),
       (3.00,.53),(2.91,.478),(2.78,.475),
       (2.66,.49),(2.61,.57),(2.62,.68),
       (2.61,.80),(2.66,.91),(2.78,.99)]
codes=[MPath.MOVETO]+[MPath.CURVE4]*6 + [MPath.CURVE4]*3 + [MPath.CURVE4]*3 + [MPath.CURVE4]*3 + [MPath.CURVE4]*3 + [MPath.CURVE4]*3
assert len(codes)==len(verts)
ax.add_patch(PathPatch(MPath(verts,codes),facecolor='#F3F6F8',edgecolor=ink,lw=1.25,joinstyle='round',zorder=2))
# Speaker grille: subtle shaded front, accented within the device silhouette.
ax.add_patch(Ellipse((2.753,.754),.229,.315,angle=0,facecolor='#7891A4',edgecolor='#4F687D',lw=.75,zorder=3))
ax.add_patch(Ellipse((2.743,.754),.126,.235,angle=0,facecolor='#374D60',edgecolor='#374D60',lw=.4,zorder=4))
line([3.095,3.095],[.31,.47],'#BBC8D2',.8,z=3)
txt(2.95,.086,'Earbud',size=8.05,weight='medium')
# External Wi-Fi access point: compact recognizable router with antennae.
txt(1.81,1.653,'External Wi-Fi $X(t)$',color='#8F4E27',size=8.1,weight='medium')
rr(1.56,1.405,.50,.117,orange,'#FFF6ED',rad=.026,lw=.95)
line([1.62,1.62],[1.525,1.575],orange,.95)
line([2.00,2.00],[1.525,1.575],orange,.95)
for x in [1.65,1.72,1.79]:
    ax.add_patch(Circle((x,1.463),.011,facecolor=orange,edgecolor='none',zorder=4))
# Orthogonal external interference branches, explicit endpoints at Bluetooth receivers.
line([1.81,1.81],[1.405,1.30],orange,1.05,dash)
line([1.28,2.94],[1.30,1.30],orange,1.05,dash)
line([1.28,1.28],[1.30,.745],orange,1.05,dash)
arrow((1.28,.745),(1.05,.745),orange,1.05,dash)
arrow((2.94,1.30),(2.94,1.027),orange,1.05,dash)
# Parallel horizontal DATA and response links: identical y coordinates at both ends.
arrow((1.05,.640),(2.62,.640),blue,1.35)
txt(1.88,.718,'DATA',color=blue,size=8.1,weight='medium')
arrow((2.72,.505),(1.05,.505),teal,1.35)
txt(1.88,.422,'Response',color=teal,size=8.05,weight='medium')
fig.savefig(out/'Bluetooth_WiFi_Interference_System_Model.pdf',facecolor='white')
fig.savefig(out/'Bluetooth_WiFi_Interference_System_Model_preview.png',dpi=300,facecolor='white')
