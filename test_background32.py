import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import subprocess

import numpy as np
import cv2
from PIL import Image
from add_images import overlay_track
from background32 import Matte,mask_track,filters


class BackgroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Matte()

    def setUp(self):
        scratch=tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root=Path(scratch.name)
        self.frame=np.zeros((256,256,3),np.uint8)
        self.frames=[(t,self.frame,[(96,60,64,80)]) for t in (200,240,280)]
        self.p=np.zeros((1,1,256,256),np.float32)
        self.p[:,:,60:,96:160]=1.

    def test_no_subject(self):
        self.assertIsNone(self.model.track([(100,self.frame,[])],(256,256),'adaptive',1,self.root))
        self.assertIsNone(self.model.track(self.frames,(256,256),'full',1,self.root))

    def track(self,mode,aspect):
        with patch.object(self.model,'session') as session:
            session.run.side_effect=lambda *args:[self.p.copy()]
            return self.model.track(self.frames,(256,256),mode,aspect,self.root)

    def test_adaptive(self):
        for aspect,expected,bottom in [(1,'full',255),(2,'upper',0)]:
            name,masks=self.track('adaptive',aspect)
            self.assertEqual(name,expected)
            a=np.asarray(Image.open(self.root/masks[200]))
            self.assertEqual(a[100,128],0)
            self.assertEqual(a[10,10],255)
            self.assertEqual(a[225,5],bottom)

    def test_mixed_export(self):
        name,masks=self.track('upper',1)
        photo=self.root/'img.png'
        Image.new('RGB',(320,240),'red').save(photo)
        cards=[dict(src=photo,start=200,end=400,pos=name,masks=masks),
               dict(src=photo,start=600,end=800,pos='left',w=80,h=80,x=10,y=10,border=3)]
        overlay_track(cards,256,256,1000,self.root)
        mask_track(cards,1000,self.root)
        graph=filters(256,256,None)
        self.assertTrue(filters(256,256,'a.ass').index('subtitles=')>graph.rindex('overlay'))
        raw=subprocess.check_output(['ffmpeg','-v','error','-f','lavfi','-i',
            'color=black:s=256x256:r=25:d=1','-f','concat','-safe','0','-i','cards.ffconcat',
            '-f','concat','-safe','0','-i','masks.ffconcat','-filter_complex',graph,'-map','[vout]',
            '-fps_mode','passthrough','-pix_fmt','rgb24','-f','rawvideo','-'],cwd=self.root)
        frames=np.frombuffer(raw,np.uint8).reshape(-1,256,256,3)
        self.assertEqual(len(frames),25)
        for i,f in enumerate(frames):
            self.assertEqual(bool(f[40,40,0]>180),5<=i<10 or 15<=i<20,i)
            self.assertEqual(bool(f[40,220,0]>180),5<=i<10,i)
            self.assertLess(f[100,128,0],20)
            self.assertLess(f[225,40,0],20)
