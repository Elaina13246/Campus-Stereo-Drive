from benchmark import write
from dataset import dataset
from predict import options
import numpy as np, cv2, json, csv
from pathlib import Path
from drive import RGB

def totals(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def evaluate(kind,read,split,annotations):
    base=Path('scores')/kind
    cache=Path('cache')/kind
    detail=[];out=[];change=[]
    example=base/'examples';example.mkdir(exist_ok=True)
    assert set(annotations)<=set(split['val'])
    keys=['semantic','geometry','intersection','fusion','no_lr','global_plane']
    for k,polygons in annotations.items():
        L,R,c,t,m=read(k)
        with np.load(cache/(k+'.res.npz')) as f:
            pred={a:f[a] for a in keys}
            for idx,item in enumerate(polygons,1):
                pts=np.int32(item['points'])
                mask=cv2.fillPoly(np.zeros(t.shape,np.uint8),[pts],1).astype(bool)&m
                if not mask.any():raise ValueError(k)
                transition=np.bincount(pred['fusion'][mask&(pred['semantic']==1)],minlength=3)
                change.append([k,idx,*transition])
                for key in keys:
                    detail.append([k,idx,item['type'],key,mask.sum(),(mask&t).sum(),(mask&(pred[key]==1)).sum()])
            z=f['depth']
            depth=cv2.applyColorMap(np.uint8(255*np.clip(4/np.nan_to_num(z,nan=1e6),0,1)),cv2.COLORMAP_TURBO)
            depth[~np.isfinite(z)]=0
            rgb=[L,RGB[pred['semantic']][:,:,::-1],depth,RGB[pred['fusion']][:,:,::-1]]
            panels=[]
            for a in rgb:
                a=np.ascontiguousarray(a.copy())
                for item in polygons:cv2.polylines(a,[np.int32(item['points'])],True,(0,235,255),2)
                panels.append(cv2.resize(a,(620,187)))
            cv2.imwrite(str(example/(k+'.jpg')),np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])]))
    write(base/'change.csv','frame id unknown free blocked',change)
    write(base/'obstacles.csv','frame id type method pixels road_overlap false_free',detail)
    for part in ['dev','val']:
        data=totals(base/(part+'.csv'))
        for key in keys:
            rows=[a for a in data if a['method']==key]
            assert len(rows)==len(split[part])==len(set(x['frame'] for x in rows))
            tp,union,gt,unknown,roi=[sum(int(a[j]) for a in rows) for j in ['tp','union','gt','unknown','roi']]
            items=[a for a in detail if a[3]==key] if part=='val' else []
            total=sum(a[4] for a in items)
            out.append([part,key,100*tp/union,100*tp/gt,100*unknown/roi,
                        100*sum(a[6] for a in items)/total if total else '',
                        sum(a[6]>0 for a in items) if total else '',len(items),union-gt,gt-tp])
        dist=totals(base/(part+'_lr.csv'))
        bins=[]
        for lo in ['4','10','16','24']:
            rows=[a for a in dist if a['start']==lo]
            n=sum(int(a['pairs']) for a in rows)
            if n: bins.append([lo,rows[0]['end'],n,100*sum(int(a['consistent']) for a in rows)/n,
                               sum(float(a['sum_error']) for a in rows)/n])
        write(base/(part+'_distance.csv'),'start end pairs consistent_pct mean_lr_error_px',bins)
    write(base/'summary.csv','split method iou_pct recall_pct unknown_pct obstacle_error_pct objects_hit objects fp fn',out)
if __name__=='__main__':
    args=options()
    splits,read=dataset(args.root,args.kind)
    label=Path('annotations.json' if args.kind=='kitti' else 'city_annotations.json')
    evaluate(args.kind,read,splits,json.loads(label.read_text()) if label.exists() else {})
