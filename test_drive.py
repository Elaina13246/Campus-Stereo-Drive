import unittest
import numpy as np
from check_width import scene
from drive import ground,fuse,metrics,corridor,project

class Tests(unittest.TestCase):
    def test_threshold(self):
        for s in [.05,.1]:
            self.assertEqual(scene(2.2,0,s)['reachable'],1)
            self.assertEqual(scene(2.,0,s)['reachable'],0)
    def test_position(self):
        self.assertEqual(scene(2.,0,.1)['first_stop_m'],0)
        self.assertEqual(scene(2.,2,.1)['first_stop_m'],2)
        self.assertEqual(scene(2.,6,.1)['grid_min_m'],4.)
    def test_disconnected(self):
        grid=np.ones((10,60),bool)
        grid[5]=False
        self.assertFalse(corridor(grid,.1)[1][6:].any())
    def test_invalid(self):
        a=np.ones((6,6))
        sem=(a,0*a,0*a,a)
        self.assertTrue((fuse(sem,a*np.nan)['fusion']==0).all())
        self.assertTrue((fuse(sem,a*.2)['fusion']==2).all())
        self.assertTrue((fuse(sem,a*0)['fusion']==1).all())
    def test_conflict(self):
        x=np.zeros(2)
        g=project(x,x+7,np.array([1,2],np.uint8),x==0)
        self.assertEqual(g.max(),2)
        self.assertEqual(np.count_nonzero(g),1)
    def test_slope(self):
        x,z=np.meshgrid(np.linspace(-3,3,50),np.linspace(5,34,100))
        y=1.65+.04*z
        y[:,0]-=.3
        h,p=ground(x,y,z,z>0,1.65)
        self.assertEqual(len(p),4)
        np.testing.assert_allclose(h[:,0],.3,atol=1e-4)
    def test_metrics(self):
        s=np.array([0,1,1,2])
        r=metrics(s,np.array([1,1,0,0]),np.array([0,0,3,3]),s>=0)
        self.assertEqual(r['iou'],1/3)
        self.assertEqual(r['obstacle_error'],.5)
        self.assertEqual(r['objects_hit'],1)

if __name__=='__main__':unittest.main()
