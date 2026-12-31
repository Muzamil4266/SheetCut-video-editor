"""SheetCut 3.1 image placement and burned subtitle checks."""
import os
from pathlib import Path
import subprocess
import sys
import unittest

import cv2
import numpy as np
import test_sync28
from add_images import place
from render_edit_plan import build_ass


class ImageTests(unittest.TestCase):
    def test_vertical_insert(self):
        for H,W in [(1280,720),(480,270),(640,360)]:
            for iw,ih in [(1600,900),(900,900),(900,1600)]:
                _,side,x,y,w,h=place(np.zeros((H,W)),[],iw,ih,'center')
                self.assertEqual(side,'center')
                self.assertLessEqual(abs(x+w/2-W/2),1)
                self.assertAlmostEqual(w/h,iw/ih,delta=.02)
                self.assertLessEqual(y+h,.625*H)
                if iw>ih:
                    self.assertGreater(w,.90*W)
                    self.assertGreater(y+h/2,.45*H)

    def test_moving_face(self):
        scene=np.zeros((640,360))
        for faces in [[(90,32,245,196),(110,40,260,218)],
                      [(68,200,290,430)],[(0,0,180,500)]]:
            _,side,x,y,w,h=place(scene,faces,1600,900,None)
            self.assertLessEqual(y+h,400)
            for l,t,r,b in faces:
                self.assertTrue(x+w<=l or y+h<=t or x>=r or y>=b)
        self.assertIsNone(place(scene,[(0,0,360,640)],1600,900,None))

    def test_portrait_export(self):
        fixture=test_sync28.Sync()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.library()
        root=fixture.root
        cv2.imwrite(str(root/'lamp.jpg'),np.full((180,320,3),(0,0,245),np.uint8))
        original=build_ass(360,640,fixture.cues,{},[],'sample').encode()
        fixture.ass.write_bytes(original)
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',
                        'color=black:s=360x640:r=25:d=10','-c:v','libx264','test.mp4'],
                       cwd=root,check=True)
        subprocess.run([sys.executable,str(Path(__file__).resolve().with_name('add_images.py')),
                        'test.mp4','--folder',str(root),'--ass',str(fixture.ass)],
                       cwd=root,env=dict(os.environ,SHEETCUT_GUI='1'),check=True)
        self.assertEqual(original,fixture.ass.read_bytes())
        cap=cv2.VideoCapture(str(root/'test_images.mp4'))
        self.addCleanup(cap.release)
        for i in range(250):
            ok,frame=cap.read()
            self.assertTrue(ok)
            b,g,r=cv2.split(frame)
            red=(r>160)&(g<80)
            green=(g>160)&(r<80)
            self.assertFalse((red|green)[405:].any())
            self.assertEqual(bool(red.any()),660<=40*i<2660)
            self.assertEqual(bool(green.any()),6000<=40*i<8000)
            if red.any():
                self.assertGreater(red.sum(axis=1).max(),310)
            self.assertEqual(bool(frame[420:].max()>110),
                             500<=i*40<1100 or 6000<=i*40<6600)
