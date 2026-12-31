"""Rectified stereo + Cityscapes SegFormer. Units: metres and pixels."""
import argparse
from pathlib import Path
import json
import numpy as np
import cv2

MODEL = 'nvidia/segformer-b0-finetuned-cityscapes-1024-1024'
UNKNOWN, FREE, BLOCKED = 0, 1, 2
RGB = np.array([[132,148,171],[11,185,144],[226,93,66]],np.uint8)

def segment(bgr, model, width=1280):
    import torch
    import torch.nn.functional as F
    h,w=bgr.shape[:2]
    # Keep the image aspect ratio, pad the bottom/right to strides of 32.
    scale=width/w
    a,b=round(h*scale),round(w*scale)
    x=cv2.resize(bgr[:,:,::-1],(b,a))
    t=torch.tensor(x,dtype=torch.float32)/255.
    t=(t-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
    t=F.pad(t.permute(2,0,1)[None],(0,-b%32,0,-a%32))
    def resize(z,size):
        return F.interpolate(z,size=size,mode='bilinear',align_corners=False)
    with torch.inference_mode():
        z=resize(model(t).logits,t.shape[-2:])[:,:,:a,:b]
        p=resize(z,(h,w)).softmax(1)[0]
        score,label=p.max(0)
    return p[0].numpy(),p[1].numpy(),label.numpy(),score.numpy()

def load_model(path):
    from transformers import SegformerForSemanticSegmentation
    import torch
    torch.set_num_threads(min(torch.get_num_threads(),4))
    m=SegformerForSemanticSegmentation.from_pretrained(path).eval()
    if m.config.id2label[0]!='road' or m.config.id2label[1]!='sidewalk':
        raise ValueError('Expected Cityscapes train IDs')
    return m

def stereo(left,right,n=128,diagnostics=False):
    l,r=[cv2.cvtColor(x,cv2.COLOR_BGR2GRAY) for x in (left,right)]
    def match(a,b):
        s=cv2.StereoSGBM_create(0,n,5,P1=200,P2=800,uniquenessRatio=8,
            speckleWindowSize=80,speckleRange=2,disp12MaxDiff=0,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        return s.compute(a,b).astype(np.float32)/16
    d=match(l,r)
    dr=match(r[:,::-1],l[:,::-1])[:,::-1]
    v,u=np.indices(d.shape,dtype=np.float32)
    back=cv2.remap(dr,u-d,v,cv2.INTER_LINEAR,borderValue=-1)
    if diagnostics:return d,back
    return d,(back>0)&(d>0)&(np.abs(d-back)<=1.)

def ground(x,y,z,valid,H,local=True):
    """Y points down. Fit y=ax+bz+c; positive residual means above ground."""
    rng=np.random.default_rng(42)
    height=np.full(z.shape,np.nan,np.float32)
    planes=[]
    prev=None
    for lo,hi in ([(4,10),(10,16),(16,24),(24,35)] if local else [(4,35)]):
        use=valid&(z>=lo)&(z<hi)
        seed=use&(np.abs(x)<3.8)&(np.abs(y-H)<.45+.06*z)
        if seed.sum()<120:
            prev=None
            continue
        pts=np.column_stack([x[seed],z[seed],np.ones(seed.sum()),y[seed]])
        pts=pts[rng.choice(len(pts),min(len(pts),3500),replace=False)]
        A,t=pts[:,:3],pts[:,3]
        def plausible(p):
            if max(abs(p[:2]))>.16: return False
            if prev is None:return abs(p[2]-H)<.45
            return max(abs((p-prev)[:2]))<.09 and abs((p-prev)@[0,lo,1])<.14
        best=0
        for _ in range(200):
            k=rng.choice(len(t),3,replace=False)
            try: p=np.linalg.solve(A[k],t[k])
            except np.linalg.LinAlgError: continue
            if not plausible(p):continue
            inlier=np.abs(A@p-t)<.075
            if inlier.sum()>best:
                mask,best=inlier,inlier.sum()
        if best<.25*len(t):
            prev=None
            continue
        p=np.linalg.lstsq(A[mask],t[mask],rcond=None)[0]
        if not plausible(p):
            prev=None
            continue
        prev=p
        height[use]=p[0]*x[use]+p[1]*z[use]+p[2]-y[use]
        planes.append([lo,hi,*p.tolist()])
    return height,planes

def fuse(sem,h):
    road,walk,cls,score=sem
    flat=np.abs(h)<=.085
    high=(h>=.12).astype(np.uint8)
    _,ids,stats,_=cv2.connectedComponentsWithStats(high)
    raised=(high>0)&(stats[ids,4]>=18)
    certain=(cls!=0)&(score>=.70)
    ambiguous=(np.abs(road-walk)<.16)&(road+walk>.8)
    nearby=cv2.blur(road,(7,7))>.66
    ok=((road>=.6)&~ambiguous)|(ambiguous&nearby&(road>=.42))
    def tri(yes,no):return np.where(no,BLOCKED,np.where(yes,FREE,UNKNOWN)).astype('uint8')
    return {'semantic':tri(road>=.60,certain),'geometry':tri(flat,raised),
            'intersection':tri((road>=.60)&flat,certain|raised),
            'fusion':tri(ok&flat,certain|raised|(h<-.15))}

def corridor(free,step,width=2.2):
    # Grid edges are possible vehicle centres. Use exact contiguous cell counts.
    n=int(np.ceil(width/step-1e-8))
    I=np.pad(free.astype(int).cumsum(1),((0,0),(1,0)))
    if n>free.shape[1]:raise ValueError('Vehicle exceeds map width')
    fits=I[:,n:]-I[:,:-n]==n
    reach=np.zeros_like(fits)
    mid=(fits.shape[1]-1)/2
    reach[0]=fits[0]&(np.abs(np.arange(fits.shape[1])-mid)<=.5)
    for j in range(1,len(fits)):
        r=np.pad(reach[j-1],1)
        reach[j]=fits[j]&(r[:-2]|r[1:-1]|r[2:])
    widths=[]
    for row in free:
        edges=np.flatnonzero(np.diff(np.r_[False,row,False]))
        widths.append(int((edges[1::2]-edges[::2]).max(initial=0))*step)
    return np.array(widths),reach,n

def project(x,z,state,valid,step=.1):
    # Rows near to far. No interpolation into unseen space.
    grid=np.zeros((round(20/step),round(12/step)),np.uint8)
    keep=valid&(z>=6)&(z<26)&(abs(x)<6)
    i=((z[keep]-6)/step).astype(int)
    j=((x[keep]+6)/step).astype(int)
    np.maximum.at(grid,(i.clip(0,len(grid)-1),j.clip(0,grid.shape[1]-1)),state[keep])
    return grid

def metrics(state,road_gt,instances,roi):
    p=(state==FREE)&roi
    t=road_gt.astype(bool)&roi
    obs=(instances>0)&roi
    def frac(a,b):return float(a.sum()/b.sum()) if b.any() else None
    return dict(iou=frac(p&t,p|t),recall=frac(p&t,t),unknown=frac((state==0)&roi,roi),
                obstacle_error=frac(p&obs,obs),objects_hit=len(np.unique(instances[p&obs])),
                objects=len(np.unique(instances[obs])))

def run(left,right,cam,sem,out,gt=None):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    d,lr=stereo(left,right)
    v,u=np.indices(d.shape,dtype=np.float32)
    z=cam['fx']*cam['baseline']/np.maximum(.01,d)
    x=(u-cam['cx'])*z/cam['fx']
    y=(v-cam['cy'])*z/cam['fy']
    h,planes=ground(x,y,z,lr,cam['height'])
    states=fuse(sem,h)
    for name,valid,local in [('no_lr',d>0,True),('global_plane',lr,False)]:
        alt,_=ground(x,y,z,valid,cam['height'],local)
        states[name]=fuse(sem,alt)['fusion']
    s=states['fusion']
    grid=project(x,z,s,lr)
    widths,reach,n=corridor(grid==FREE,.1)
    bev=RGB[grid]
    i,j=np.nonzero(reach)
    bev[i,j+n//2]=[255,225,94]
    info={'planes':planes,'lr_fraction':float(lr.mean()),'pixels':{},
          'reachable_rows':int(reach.any(1).sum())}
    def save(name,rgb):
        if not cv2.imwrite(str(out/(name+'.png')),rgb[:,:,::-1]):raise IOError(name)
    for name,state in states.items():
        info['pixels'][name]=np.bincount(state.ravel(),minlength=3).tolist()
        save(name,RGB[state])
    if gt is not None:
        info['evaluation']={k:metrics(a,gt['road'],gt['instances'],gt['roi'].astype(bool)) for k,a in states.items()}
    save('bev',bev[::-1])
    save('overlay',cv2.addWeighted(left[:,:,::-1],.46,RGB[s],.54,0))
    for key,val,mask in [('prob',sem[0],np.ones_like(lr)),('disparity',d/75,lr)]:
        col=cv2.applyColorMap(np.uint8(255*np.clip(val,0,1)),cv2.COLORMAP_TURBO)
        col[~mask]=[42,34,26]
        save(key,col[:,:,::-1])
    np.savez_compressed(out/'arrays.npz',prob=sem[0],disparity=d,lr=lr,height=h,
                        grid=grid,reach=reach,widths=widths,**states)
    (out/'summary.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(out, info['pixels']['fusion'],len(planes),info['reachable_rows'])

if __name__=='__main__':
    a=argparse.ArgumentParser()
    for key in ('left','right','camera'):a.add_argument('--'+key,required=True)
    a.add_argument('--model',default=MODEL)
    a.add_argument('--out',default='result')
    a.add_argument('--gt')
    args=a.parse_args()
    L,R=cv2.imread(args.left),cv2.imread(args.right)
    if L is None or R is None or L.shape!=R.shape:raise ValueError('Check stereo pair')
    run(L,R,json.loads(Path(args.camera).read_text()),segment(L,load_model(args.model)),
        args.out,np.load(args.gt) if args.gt else None)
