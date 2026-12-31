from dataset import dataset
from drive import *
import time
def options():
    p=argparse.ArgumentParser()
    p.add_argument('root')
    p.add_argument('--kind',choices=['city','kitti'],default='kitti')
    p.add_argument('--model',default=MODEL)
    p.add_argument('--jobs',type=int,default=1)
    return p.parse_args()
if __name__=='__main__':
    args=options()
    splits,read=dataset(args.root,args.kind)
    dest=Path('cache')/args.kind
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'split.json').write_text(json.dumps(splits,indent=2))
    model=load_model(args.model)
    import torch
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    start=time.time()
    for i,k in enumerate(splits['dev']+splits['val']):
        out=dest/(k+'.npz')
        if out.exists():continue
        L,R,c,t,m=read(k)
        assert L.shape==R.shape and t.shape==L.shape[:2]
        s=segment(L,model,960)
        np.savez(dest/(k+'.tmp.npz'),s[0],s[1],s[2].astype('uint8'),s[3])
        (dest/(k+'.tmp.npz')).rename(out)
        print(i,k,round(time.time()-start,2),flush=True)
