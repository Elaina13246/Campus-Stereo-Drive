"""Draw the controlled comparison from the same grid rules as check_width.py."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties
import numpy as np
from drive import corridor
from check_width import layout
import sys
font=FontProperties(fname=sys.argv[1]) if len(sys.argv)>1 else FontProperties(family='SimHei')
fig,axes=plt.subplots(1,3,figsize=(14,5.7))
for ax,d,title in zip(axes,[0,2,6],['入口受阻','中段受阻','连续可达']):
    free=layout(2,d,.05)
    w,r,n=corridor(free,.05)
    ax.set(xlim=(-1,11),ylim=(-3,3),aspect='equal',facecolor='#edf2f7')
    ax.set_xticks([0,2,4,6,8,10])
    ax.set_yticks([])
    ax.tick_params(labelsize=14,colors='#3c536c',length=3)
    for spine in ax.spines.values():spine.set_color('#9aafc1')
    ax.set_title(f'错开 {d} m  ·  {title}',fontproperties=font,fontsize=18,pad=14,color='#183a59')
    ax.set_xlabel(f'最窄处 {min(w):.2f} m',fontproperties=font,fontsize=17,color='#183a59',labelpad=10)
    ax.axhline(0,ls='--',lw=1,c='#a2b7ca')
    for x,y in [(0,1),(d,-3)]:
        ax.add_patch(Rectangle((x,y),4,2,color='#465d77'))
        ax.add_patch(Rectangle((x+3.15,y+.08),.73,1.84,color='#8197ad'))
        ax.add_patch(Rectangle((x+3.55,y+.24),.18,1.52,color='#d6e0ea'))
    i,j=np.nonzero(r)
    ax.scatter((i+.5)*.05-1,3-(j+n/2)*.05,s=1.5,marker='s',lw=0,color='#12af92')
    stop=np.flatnonzero(~r.any(1))
    if len(stop):
        z=stop[0]*.05-1
        ax.plot([z,z],[-1,1],lw=4,c='#d54f33')
        ax.text(z+.32,0,f'{z:.0f} m',ha='left',va='center',color='#b0351d',fontsize=15)
fig.subplots_adjust(left=.012,right=.99,top=.95,bottom=.15,wspace=.09)
fig.savefig('corridors.png',bbox_inches='tight',pad_inches=.08,dpi=220)
