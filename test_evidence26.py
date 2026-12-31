import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import cv2
import numpy as np
from evidence26 import Events,Views,camera,residual,refine,body_points
from text26 import organize
from recognition23 import pack
from edit_common import load_transcript


class TestEvidence(unittest.TestCase):
    def setUp(self):
        self.gray=np.random.default_rng(42).integers(0,256,(180,320),dtype=np.uint8)
        self.log=[]
        self.events=Events(lambda *r:self.log.append(r))

    def test_pan(self):
        g=cv2.warpAffine(self.gray,np.float32([[1,0,8],[0,1,4]]),(320,180))
        fit=camera(self.gray,g)
        self.assertIsNotNone(fit)
        p=np.array([.4,.5])
        np.testing.assert_allclose(residual(fit,g.shape,p,p+[8/320,4/180]),0,atol=.005)
        self.assertGreater(residual(fit,g.shape,p,p+[.15,.1])[0],.1)

    def test_no_fit(self):
        self.assertIsNone(camera(self.gray,self.gray,[np.array([0.,0.,1.,1.])]))

    def test_return_view(self):
        v=Views(lambda *args:self.log.append(args))
        for t in (0,500,3000):v.add(t,self.gray)
        self.assertEqual(len(self.log),1)
        self.assertIn('similar view',str(self.log))

    def test_motion(self):
        for i,y in enumerate([.3,.42]):
            self.events.update(i*500,self.gray,{1:('person',np.array([.1,.1,.6,.8]))},
                               [(np.array([.4,y]),np.array([.4,y+.03]),0)],{})
        self.assertIn('dy=+12%',str(self.log))

    def approach(self,reset=False,other='person'):
        for i,x in enumerate([.2,.58,.59]):
            if i==1 and reset:self.events.reset()
            self.events.update(500*i,self.gray,{1:('person',np.array([0.,.1,.6,.7])),
                2:(other,np.array([.6,.1,.3,.7]))},[],{1:{9:np.array([x,.3])},2:{5:np.array([.6,.3])}})

    def test_shoulder(self):
        self.approach()
        self.assertIn('shoulder',str(self.log))
        self.assertIn('stays near',str(self.log))

    def test_object(self):
        self.approach(other='cup')
        self.assertIn('wrist9 to O2(cup)',str(self.log))

    def test_cut(self):
        self.approach(True)
        self.assertFalse(self.log)

    def test_pose_geometry(self):
        points=np.zeros((17,3))
        points[9]=[.5,.5,.8]
        net=SimpleNamespace(get_inputs=lambda:[SimpleNamespace(name='in',type='tensor(int32)')],
                            run=lambda *args:[points])
        result=body_points(net,np.zeros((300,500,3),np.uint8),np.array([.1,.1,.4,.6]))
        self.assertEqual(list(result),[9])
        np.testing.assert_allclose(result[9],[.3,.4])

    def test_tile(self):
        det=SimpleNamespace(detect=lambda f:[('cup',.8,np.array([.2,.2,.2,.2]))])
        im=np.zeros((600,300,3),np.uint8)
        items=refine(det,im,[],0)
        np.testing.assert_allclose(items[0][2],[.2,.6,.2,.1])
        self.assertEqual(len(refine(det,im,items,0)),1)

    def test_caption(self):
        lines=['I checked the signal','checked the signal','Saved 21%','Saved 22%',
               'More examples','Bigger picture']
        rows=[(i*500,f'{i*500} @50,65 0.95 "{s}"\n') for i,s in enumerate(lines)]
        rows.extend((i*500,f'{i*500} @10,15 0.95 "{s}"\n') for i,s in enumerate(['candy','andy','ndy']))
        out=organize(rows,[])
        self.assertEqual(len(out),8)
        self.assertEqual(str(out).count('recurring lettering'),3)
        self.assertIn('21%',str(out))
        self.assertIn('22%',str(out))

    def test_json(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'transcript.json'
            p.write_text(json.dumps([dict(start=1,end=2,text='Wake up')]))
            speech=load_transcript(p,3000,'s')
            out=organize([(1600,'1600 @50,65 0.95 "WAKE UP!"\n')],speech)
            self.assertIn('speech@1000-2000',str(out))
            self.assertNotIn('speech@',str(organize([(3000,'3000 @50,65 0.95 "WAKE UP!"\n')],speech)))

    def test_caps(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'log'
            p.write_text(''.join(json.dumps([i,k,'x'*70])+'\n' for i in range(400)
                                for k in ('action','context','object','text','relation')))
            for size in (500,1200,10000,50000):
                self.assertLessEqual(len(pack(p,'ok',size)),size)

    def test_joint_angles(self):
        from evidence26 import posture
        pose={5:np.array([.2,.3]),6:np.array([.6,.3]),7:np.array([.2,.5]),
              9:np.array([.4,.5]),11:np.array([.2,.8]),12:np.array([.6,.8])}
        self.assertEqual(posture(pose,(180,320)),{'torso from vertical':0,'joint7':90})
        self.assertFalse(posture({5:pose[5]},(180,320)))
