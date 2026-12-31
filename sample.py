from drive import load_model,segment,run,MODEL
from pathlib import Path
import cv2,json,sys,zipfile
import numpy as np
model=load_model(sys.argv[2] if len(sys.argv)>2 else MODEL)
with zipfile.ZipFile(sys.argv[1]) as z:
    for i in range(0,101,20):
        def read(c):
            f=next(k for k in z.namelist() if k.endswith(f'image_0{c}/data/{i:010d}.png'))
            return cv2.imdecode(np.frombuffer(z.read(f),np.uint8),1)
        L,R=read(2),read(3)
        run(L,R,json.loads(Path('kitti.json').read_text()),segment(L,model),f'result/{i:03d}')
