import unittest
import numpy as np
import cv2
from action_map33 import Actions, Outcomes, movement, grid
from vision23 import Tracker

class TestActions(unittest.TestCase):
    def setUp(self):
        self.a=Actions(160,240)
        self.base=np.zeros((240,160,3),np.uint8)
        self.a.push(0,self.base)

    def test_colour_reversal(self):
        b=self.base.copy()
        for i in range(1,10):
            b=b.copy()
            cv2.line(b,(10,120),(10+10*i,120+5*i),(0,0,255),2)
            self.a.push(100*i,b)
        self.a.push(1100,self.base)
        self.assertIn('draw then erase',self.a.section(5000))

    def test_progress_bar(self):
        for i in range(1,10):
            b=self.base.copy()
            cv2.line(b,(10,120),(10+10*i,120),(0,0,255),2)
            self.a.push(100*i,b)
        self.a.push(1100,self.base)
        s=self.a.section(2000)
        self.assertIn('progress bar',s)
        self.assertNotIn('draw then erase',s)

    def test_wait_and_budget(self):
        for t in range(100,8000,100):self.a.push(t,self.base)
        self.assertEqual('',self.a.section(100))
        self.assertIn('low visual change',self.a.section(500))
        self.assertLessEqual(len(self.a.section(170)),170)

    def test_cut_resets(self):
        for t in range(100,1200,100):
            self.a.push(t,np.full_like(self.base,255*((t//100)%2)))
        self.assertEqual(self.a.section(2000),'')

    def test_resize(self):
        for i in range(9):
            b=self.base.copy()
            for x,y in [(20,60),(80+i*5,60),(80+i*5,150+i*5)]:
                cv2.circle(b,(x,y),6,(0,40,240),-1)
            self.a.push(i*100+100,b)
        self.assertIn('enlarge',self.a.section(2000))

    def test_grid(self):
        b=self.base.copy()
        for y in range(50,200,25):cv2.line(b,(10,y),(150,y),(0,0,200))
        for x in range(10,151,35):cv2.line(b,(x,50),(x,175),(0,0,200))
        self.assertEqual(tuple(map(len,grid(b))),(6,5))

    def test_affine(self):
        a=np.random.default_rng(42).integers(0,255,(240,160),dtype='uint8')
        b=cv2.warpAffine(a,np.float32([[1,0,6],[0,1,2]]),(160,240))
        self.assertAlmostEqual(movement(a,b)[0][1],6/160,delta=.01)

    def test_confirmation(self):
        e=[]
        h=Outcomes(lambda *v:e.append(v))
        for i,s in enumerate(['Copy','Paste','Copied','Table pasted']):
            h.push(500*i,[(50,75,s,.95)])
        self.assertEqual(len(e),1)
        self.assertIn('1000-1500ms',e[0][2])

    def test_persistent_toasts(self):
        e=[]
        h=Outcomes(lambda *v:e.append(v))
        for t,word in [(455000,'Copied'),(456000,'Copied'),(458500,'Table pasted'),(459000,'Table pasted')]:
            h.push(t,[(50,78,word,.95)])
        self.assertEqual(len(e),1)
        self.assertIn('455000-458500ms',e[0][2])

    def test_share_panel(self):
        e=[]
        h=Outcomes(lambda *v:e.append(v))
        for t in range(0,5000,500):
            h.push(t,[(50,50,'Generating PDF...',.95)]+([(15,60,'Sharing 1 file',.96)] if t>=1000 else []))
        self.assertEqual(len(e),1)
        self.assertIn('0-1000ms',e[0][2])
        self.assertIn('send unknown',e[0][2])

    def test_weak_label(self):
        out=[]
        tr=Tracker(lambda *args:out.append(args))
        for t in (0,500,1000):tr.update(t,[('car',.54,np.array([.2,.2,.2,.2]))])
        tr.reset()
        self.assertFalse(out)

    def test_marker_pair(self):
        for i in range(6):
            b=self.base.copy()
            for x in [40+i*5,120-i*5]:cv2.circle(b,(x,115),4,(135,135,135),-1)
            self.a.push(100+i*100,b)
        self.assertIn('markers together',self.a.section(1000))
