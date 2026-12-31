import unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import context25 as c

class ContextTests(unittest.TestCase):
    def setUp(self):
        self.log=[]
        self.frame=np.full((180,320,3),195,np.uint8)
        self.labels=Path(__file__).with_name('imagenet_classes.txt').read_text(encoding='utf8').splitlines()
        self.ctx=c.Context(None,self.labels,lambda *r:self.log.append(r))

    def probs(self,label):
        p=np.zeros(1000)
        p[self.labels.index(label)]=.94
        return p

    def test_input_scale(self):
        class Net:
            def get_inputs(self):return [SimpleNamespace(name='rgb')]
            def run(self,_,x):
                np.testing.assert_allclose(x['rgb'][0,:,0,0],[1,128/255,0],rtol=1e-6)
                return [np.zeros((1,1000))]
        self.frame[:]=(0,128,255)
        self.assertAlmostEqual(float(c.classify(Net(),self.frame).sum()),1)

    def test_agreement(self):
        with patch.object(c,'classify',return_value=self.probs('mountain bike')):
            for t in (0,500):self.ctx.add(t,self.frame,{'bicycle':.35})
            self.ctx.flush()
        self.assertIn('possible bicycle',str(self.log))

    def test_no_cross_cut_or_crop_votes(self):
        with patch.object(c,'classify',return_value=self.probs('alp')):
            for t in [0,500]:
                self.ctx.add(t,self.frame,{})
                self.ctx.flush()
            self.assertFalse(self.log)
            for t in [1000,1500]:self.ctx.add(t,self.frame,{})
            self.ctx.flush()
        self.assertIn('mountain terrain',str(self.log))

    def test_unknown(self):
        with patch.object(c,'classify',return_value=self.probs('candle')):
            for t in [0,500,1000]:self.ctx.add(t,self.frame,{'person':.36})
            self.ctx.flush()
        self.assertFalse(self.log)

    def test_animal_candidate(self):
        self.frame[60:74,100:120]=(15,89,198)
        with patch.object(c,'classify',return_value=self.probs('red fox')):
            self.ctx.add(0,self.frame,{})
            self.assertFalse(self.log)
            self.ctx.add(500,self.frame,{})
        self.assertIn('possible animal',str(self.log))
        self.assertNotIn('fox',str(self.log))

    def test_flow(self):
        arrs={k:np.zeros(10) for k in ('mag','res','zin','zout','spin')}
        arrs['mag'][1:5]=4
        arrs['spin'][:]=.75
        arrs['t']=np.arange(10)*250
        c.flow_events(arrs,[dict(start_i=0,end_i=10)],self.ctx.emit)
        self.assertIn('slows',str(self.log))
        self.assertIn('clockwise',str(self.log))
