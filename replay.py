"""Offline reproduction from actual cached SegFormer outputs for frame 20."""
import cv2,json,numpy as np
from pathlib import Path
from drive import run
with np.load('example/semantic.npz') as f:
    sem=tuple(f['arr_'+str(i)] for i in range(4))
run(cv2.imread('example/left.png'),cv2.imread('example/right.png'),
    json.loads(Path('kitti.json').read_text()),sem,'replay')
with np.load('result/020/arrays.npz') as ref,np.load('replay/arrays.npz') as test:
    for key in ('fusion','grid','reach'):
        print(key,'agreement',float(np.mean(ref[key]==test[key])))
