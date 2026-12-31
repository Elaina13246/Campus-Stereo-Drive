"""Paired evaluation. Ground truth is only read for scoring, never for fitting."""
from predict import options
from dataset import dataset
from drive import *
import csv,time

def process(k):
    path=cache/(k+'.npz')
    if not path.exists():raise FileNotFoundError('Run predict.py first: '+str(path))
    with np.load(path) as f:sem=tuple(f['arr_'+str(i)] for i in range(4))
    L,R,c,t,m=read(k)
    d,b=stereo(L,R,128 if args.kind=='kitti' else 160,True)
    err=np.abs(d-b)
    pair=(d>0)&(b>0)
    lr=pair&(err<=1.)
    v,u=np.indices(d.shape,dtype=np.float32)
    z=c['baseline']*c['fx']/np.maximum(.01,d)
    x=(u-c['cx'])*z/c['fx'];y=(v-c['cy'])*z/c['fy']
    h,pl=ground(x,y,z,lr,c['height'])
    states=fuse(sem,h)
    for key,ok,local in [('no_lr',d>0,True),('global_plane',lr,False)]:
        a,_=ground(x,y,z,ok,c['height'],local)
        states[key]=fuse(sem,a)['fusion']
    grid=project(x,z,states['fusion'],lr)
    widths,reach,n=corridor(grid==FREE,.1)
    stats=[]
    for lo,hi in [(4,10),(10,16),(16,24),(24,35)]:
        roi=pair&(z>=lo)&(z<hi)&m
        stats.append([k,lo,hi,roi.sum(),lr[roi].sum(),err[roi].sum(dtype=float)])
    rows=[]
    for key,s in states.items():
        p=(s==FREE)&m
        gt=t&m
        rows.append([k,key,(p&gt).sum(),(p|gt).sum(),gt.sum(),((s==0)&m).sum(),m.sum()])
    np.savez_compressed(cache/(k+'.res.npz'),**states,depth=np.where(lr,z,np.nan),height=h,
                        classes=sem[2],grid=grid,widths=widths,reach=reach)
    return rows,stats,[k,len(pl),lr.sum(),d.size,reach.any(1).sum()]

def write(path,header,rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(header.split());w.writerows(rows)

if __name__=='__main__':
    args=options()
    cache=Path('cache')/args.kind
    out=Path('scores')/args.kind
    out.mkdir(exist_ok=True,parents=True)
    splits,read=dataset(args.root,args.kind)
    assert splits==json.loads((cache/'split.json').read_text())
    (out/'split.json').write_text(json.dumps(splits,indent=2))
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1)
    for part,files in splits.items():
        rows=[];stats=[];grids=[]
        with ThreadPoolExecutor(args.jobs) as pool:
            for i,(a,b,c) in enumerate(pool.map(process,files)):
                rows.extend(a);stats.extend(b);grids.append(c)
                if i%10==0:print(part,i,flush=True)
        write(out/(part+'.csv'),'frame method tp union gt unknown roi',rows)
        write(out/(part+'_lr.csv'),'frame start end pairs consistent sum_error',stats)
        write(out/(part+'_bev.csv'),'frame segments consistent pixels reachable_rows',grids)
