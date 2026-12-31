"""Recompute paired changes and validate all shipped score tables offline."""
import csv,json
from pathlib import Path
import numpy as np
root=Path('scores/kitti')
def rows(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
s=json.loads((root/'split.json').read_text())
assert len(set(s['dev']+s['val']))==200
ann=json.loads(Path('annotations.json').read_text())
assert len(ann)==30 and set(ann)<=set(s['val'])
for a in rows('summary.csv'):
    items=[r for r in rows(a['split']+'.csv') if r['method']==a['method']]
    assert len(items)==100 and set(i['frame'] for i in items)==set(s[a['split']])
    tp,u,g,q,n=[sum(int(i[k]) for i in items) for k in ('tp','union','gt','unknown','roi')]
    np.testing.assert_allclose([100*tp/u,100*tp/g,100*q/n],[float(a[k]) for k in ('iou_pct','recall_pct','unknown_pct')])
    if a['split']=='val':
        obs=[o for o in rows('obstacles.csv') if o['method']==a['method']]
        assert set(i['frame'] for i in obs)==set(ann)
        err=sum(int(i['false_free']) for i in obs)
        np.testing.assert_allclose(100*err/sum(int(i['pixels']) for i in obs),float(a['obstacle_error_pct']))
        assert sum(int(i['false_free'])>0 for i in obs)==int(a['objects_hit'])
t=rows('change.csv')
print('From semantic false-free pixels to unknown, free and blocked:',
      [sum(int(i[k]) for i in t) for k in ['unknown','free','blocked']])
print('All splits and summary metrics checked.')
