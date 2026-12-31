"""Two parked vehicles in a 6 m road. No network, weights or labelled data."""
import csv
from pathlib import Path
import numpy as np
from drive import corridor

def layout(gap,offset,step):
    x=np.round(np.arange(round(6/step))*step+step/2-3,5)[None,:]
    z=np.round(np.arange(round(13/step))*step+step/2-1,5)[:,None]
    left=(z>=0)&(z<4)&(x<-gap/2)
    right=(z>=offset)&(z<offset+4)&(x>gap/2)
    return ~(left|right)

def scene(gap,offset,step):
    free=layout(gap,offset,step)
    w,reach,n=corridor(free,step)
    target=gap if offset<4 else 3+gap/2
    stop=np.flatnonzero(~reach.any(1))
    return dict(gap_m=gap,offset_m=offset,cell_m=step,true_min_m=target,
                grid_min_m=round(float(w.min()),4),first_min_m=round(int(w.argmin())*step-1,4),
                first_stop_m=round(int(stop[0])*step-1,4) if len(stop) else '',
                width_ok=int(target>=2.2),grid_width_ok=int(w.min()>=2.2-1e-8),
                reachable=int(not len(stop)))

if __name__=='__main__':
    rows=[scene(g,d,s) for s in (.05,.1) for g in (2.,2.1,2.15,2.2,2.25,2.3,2.4)
          for d in (0,2,4,6)]
    Path('result').mkdir(exist_ok=True)
    with open('result/width.csv','w',newline='') as f:
        c=csv.DictWriter(f,fieldnames=list(rows[0]))
        c.writeheader()
        c.writerows(rows)
    for s in (.05,.1):
        r=[a for a in rows if a['cell_m']==s]
        print(s,len(r),sum(a['grid_width_ok']==a['width_ok'] for a in r),
              max(abs(a['grid_min_m']-a['true_min_m']) for a in r))
