import time
import unittest
import numpy as np
from vision23 import model
from skeleton261 import Skeleton,Sequences,angles,native


class Tests261(unittest.TestCase):
    def setUp(self):
        self.log=[]
        self.seq=Sequences(lambda *a:self.log.append(a))

    def test_model(self):
        pipeline=Skeleton(model('models23/pose261.onnx'))
        pipeline.read(np.zeros((320,240,3),np.uint8),np.array([0.,0.,1.,1.]),time.monotonic()+20)
        self.assertGreater(pipeline.calls,0)
        self.assertTrue(np.all(pipeline.tensor==0))

    def test_crop(self):
        frame=np.zeros((256,256,3),np.uint8)
        frame[:]=(255,127,32)
        output=np.empty((1,3,256,256),np.float32)
        native().sc_crop(frame,256,256,np.array([-1.,0.,256.]),output)
        self.assertTrue(np.all(output[:,:,:,0]==0))
        np.testing.assert_allclose(output[0,:,2,2],[32/255,127/255,1],atol=1e-6)

    def test_decode(self):
        pred=np.zeros((39,5),np.float32)
        pred[[0,11,12,13,14,15,16,23,24,25,26,27,28]]=[128,120,0,4,4]
        pred[15,3]=-2
        pred[27,1]=310
        xy=np.empty((17,2))
        n=native().sc_decode(pred.ravel(),np.array([0.,0.,256.]),256,256,np.array([0.,0.,1.,1.]),xy)
        self.assertEqual(n,11)
        self.assertLess(xy[9,0],0)
        self.assertLess(xy[15,0],0)
        self.assertEqual(xy[10,0],.5)

    def frame(self,t,head=.2,wrist=.7,x=.4):
        p={0:[.5,head],5:[.4,.35],6:[.6,.35]}
        if wrist is not None:p[9]=[x,wrist]
        self.seq.step(t,{3:{j:np.array(v) for j,v in p.items()}},(300,300))

    def test_lower(self):
        for t,y in enumerate([.2,.34,.36]):self.frame(t*500,y)
        self.assertIn('head lowered',str(self.log))

    def test_raise(self):
        for t,y in enumerate([.7,.21,.21]):self.frame(t*500,wrist=y,x=.5)
        self.assertIn('raised above',str(self.log))
        self.assertIn('near face',str(self.log))

    def test_reach(self):
        for t,x in enumerate([.4,.1,.1]):self.frame(t*500,wrist=.4,x=x)
        self.assertIn('arm extended',str(self.log))

    def test_discontinuity(self):
        self.frame(0)
        self.seq.reset()
        self.frame(500,.35)
        self.frame(1000,.35)
        self.frame(2000,wrist=.7)
        self.frame(2500,wrist=None)
        self.frame(3000,wrist=.1)
        self.assertNotIn('possible',str(self.log))

    def test_angles(self):
        for theta in (20,60,90,120,160):
            v=np.radians(theta)
            p={5:np.array([.7,.5]),7:np.array([.5,.5]),9:np.array([.5+.2*np.cos(v),.5+.2*np.sin(v)])}
            self.assertAlmostEqual(angles(p,(300,300))['joint7'],theta,delta=.1)

    def test_duplicate_pose(self):
        from skeleton261 import distinct
        poses={i:{j:np.array(p) for j,p in [(0,[.6,.4]),(5,[.5,.5]),(6,[.7,.5])]} for i in [1,2]}
        tracks={1:('person',np.array([.3,.2,.6,.7])),2:('person',np.array([.1,.2,.6,.7]))}
        self.assertEqual(list(distinct(poses,tracks)),[1])

    def test_hand_object_and_shoulder(self):
        from skeleton261 import Interaction
        demo=Interaction(lambda *a:self.log.append(a))
        for i,y in enumerate([.6,.5,.25]):
            p={j:np.array(v) for j,v in [(0,[.5,.2]),(5,[.4,.4]),(6,[.6,.4]),(9,[.5,y])]}
            demo.step(500*i,{1:p,2:{5:np.array([.5,y])}},
                      {2:('person',np.array([.4,.1,.5,.8])),3:('cup',np.array([.47,y-.03,.06,.06]))},(300,300))
        self.assertIn('O2.shoulder',str(self.log))
        self.assertIn('cup brought near face',str(self.log))

    def test_no_contact_across_cut(self):
        from skeleton261 import Interaction
        demo=Interaction(lambda *a:self.log.append(a))
        for i in range(3):
            if i==1:demo.reset()
            demo.step(500*i,{1:{5:np.array([.3,.3]),6:np.array([.7,.3]),9:np.array([.6,.6])}},
                      {2:('cup',np.array([.59,.59,.1,.1]))},(300,300))
        self.assertFalse(self.log)
