import tempfile,json,unittest
from pathlib import Path
import cv2,numpy as np
from dataset import dataset
class TestLoader(unittest.TestCase):
    def test_city_layout(self):
        # A directory fixture only, never counted as a dataset experiment.
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for split,city in [('train','examplea'),('val','exampleb')]:
                for name in ['camera','gtFine','leftImg8bit','rightImg8bit']:
                    (root/name/split/city).mkdir(parents=True)
                for i in range(100):
                    k=f'{city}_{i:06d}_000019'
                    img=np.zeros((3,4,3),np.uint8)
                    for name in ['leftImg8bit','rightImg8bit']:
                        cv2.imwrite(str(root/name/split/city/(k+'_'+name+'.png')),img)
                    gt=np.array([[7,8,0,255]]*3,np.uint8)
                    cv2.imwrite(str(root/'gtFine'/split/city/(k+'_gtFine_labelIds.png')),gt)
                    (root/'camera'/split/city/(k+'_camera.json')).write_text(json.dumps(dict(
                        intrinsic=dict(fx=1000,fy=1000,u0=2,v0=1),extrinsic=dict(baseline=.22,z=1.5))))
            s,read=dataset(root,'city')
            for split in s:
                L,R,c,t,m=read(s[split][0])
                self.assertEqual(c['baseline'],.22)
                self.assertEqual(t.sum(),3)
                self.assertEqual(m.sum(),6)
                self.assertEqual(L.shape,R.shape)
