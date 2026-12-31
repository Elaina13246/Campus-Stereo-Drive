from pathlib import Path
from zipfile import ZipFile
import cv2, numpy as np,json,random

def dataset(root,kind):
    root=Path(root)
    if kind=='kitti':
        l=ZipFile(root/'data_road.zip')
        r=ZipFile(root/'data_road_right.zip')
        names=[Path(k).stem for k in l.namelist() if 'training/image_2/' in k and k.endswith('.png')]
        splits={'dev':[],'val':[]}
        for group,n in [('um',34),('umm',33),('uu',33)]:
            files=sorted(k for k in names if k.startswith(group+'_'))
            random.Random(42).shuffle(files)
            splits['dev']+=files[:n];splits['val']+=files[n:2*n]
        def read(k):
            def im(z,key):
                return cv2.imdecode(np.frombuffer(z.read(('data_road/' if z is l else '')+'training/'+key+'.png'),np.uint8),1)
            left=im(l,'image_2/'+k)
            right=im(r,'image_3/'+k)
            gt=im(l,'gt_image_2/'+k.replace('_','_road_'))
            data={line.split(':')[0]:np.fromstring(line.split(':')[1],sep=' ') for line in l.read('data_road/training/calib/'+k+'.txt').decode().splitlines() if ':' in line}
            a,b=data['P2'],data['P3']
            cam=dict(fx=a[0],fy=a[5],cx=a[2],cy=a[6],baseline=a[3]/a[0]-b[3]/b[0],height=1.65)
            return left,right,cam,gt[:,:,0]>0,gt[:,:,2]>0
    else:
        splits={};lookup={}
        for dst,split in [('dev','train'),('val','val')]:
            candidates=sorted((root/'leftImg8bit'/split).glob('*/*_leftImg8bit.png'))
            random.Random(42).shuffle(candidates)
            for f in candidates:lookup[f.stem[:-12]]=f
            splits[dst]=[f.stem[:-12] for f in candidates[:100]]
        def read(k):
            f=lookup[k]
            def path(folder,ext):
                return str(root/folder/f.parts[-3]/f.parts[-2]/(k+'_'+ext))
            left=cv2.imread(str(f));right=cv2.imread(path('rightImg8bit','rightImg8bit.png'))
            gt=cv2.imread(path('gtFine','gtFine_labelIds.png'),0)
            params=json.loads(Path(path('camera','camera.json')).read_text())
            a=params['intrinsic'];b=params['extrinsic']
            cam=dict(fx=a['fx'],fy=a['fy'],cx=a['u0'],cy=a['v0'],baseline=b['baseline'],height=b['z'])
            return left,right,cam,gt==7,np.isin(gt,[7,8,11,12,13,17,19,20,21,22,23,24,25,26,27,28,31,32,33])
    assert all(len(s)==100 for s in splits.values()) and not set(splits['dev'])&set(splits['val'])
    return splits,read
