"""Verify C++ coverage against independent frame counts, including VFR and flashes."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from frame_scan27 import FrameScan


class Tests27(unittest.TestCase):
    def test_identical(self):
        s=FrameScan(128,80)
        frame=np.zeros((80,128,3),np.uint8)
        for i in range(240):s.push(frame,i*8333)
        self.assertEqual(s.out[13],240)
        self.assertEqual(s.moving+s.cuts+s.reversals,0)
        self.assertEqual(s.targets(),[])
        self.assertIn('adjacent pairs=239',s.summary())

    def test_motion(self):
        s=FrameScan(192,128)
        first=np.random.default_rng(31).integers(0,256,(128,192,3),np.uint8)
        s.push(first,0)
        s.push(np.roll(first,2,axis=1),16667)
        self.assertGreater(s.out[7],100)
        self.assertAlmostEqual(s.out[8],2.,delta=.1)
        self.assertAlmostEqual(s.out[9],0.,delta=.1)

    def test_limits(self):
        s=FrameScan(64,64)
        for i in range(75):
            s.push(np.full((64,64,3),255*(i%2),np.uint8),i*40000)
        for cap in (0,99,250,550,1000,10000):
            self.assertLessEqual(len(s.section(cap)),cap)
        with self.assertRaises(RuntimeError):s.push(np.zeros((64,64,3),np.uint8),0)

    def encoded(self,fps,vf,expected):
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/'time test.mkv'
            out=Path(d)/'sheet.txt'
            subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i',f'color=gray:s=320x180:r={fps}:d=4',
                '-vf',vf,'-fps_mode','passthrough','-c:v','ffv1',str(src)],check=True)
            count=int(subprocess.check_output(['ffprobe','-v','error','-select_streams','V:0','-count_frames',
                '-show_entries','stream=nb_read_frames','-of','csv=p=0',str(src)]))
            self.assertEqual(count,expected)
            subprocess.run([sys.executable,str(Path(__file__).with_name('video_signal_sheet.py')),
                str(src),'--out',str(out),'--no-ocr','--no-objects','--event-fps','8'],check=True)
            sheet=out.read_text(encoding='utf8')
            self.assertIn(f'Decoded={count} C++ checks={count} adjacent pairs={count-1}',sheet)
            self.assertLessEqual(len(sheet),200000)
            return sheet

    def test_one_frame_60(self):
        s=self.encoded(60,"drawbox=x=80:y=50:w=35:h=26:color=red:t=fill:enable='eq(n,61)'",240)
        self.assertIn('1017.000ms f61 one-frame return?',s)

    def test_vfr(self):
        s=self.encoded(30,"select='lt(n,60)+gte(n,60)*not(mod(n,3))'",80)
        self.assertIn('lastPTS=3900.000ms',s)
