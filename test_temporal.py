"""Use python -m unittest test_spatial test_temporal from the SheetCut folder."""
import sys
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from temporal_scan import AdaptiveVisual,rate


class TemporalTests(unittest.TestCase):
    def clip(self,start,end,n=48):
        v=AdaptiveVisual(16)
        for i in range(n):
            frame=np.full((160,160,3),100,np.uint8)
            if start<=i<end:
                frame[80:100,60:80]=(240,100,30)
            v.probe(frame,round(i*62.5))
        return v

    def test_short_return(self):
        v=self.clip(17,18)
        output=v.section(12000)
        self.assertIn('near-return',output)
        self.assertIn('gray>blue back@',output)
        self.assertIn('peak=1062ms',output)

    def test_held(self):
        v=self.clip(16,48)
        output=v.section(12000)
        self.assertIn('still@',output)
        self.assertIn('gray>blue held',output)
        self.assertNotIn('near-return',output)

    def test_last_frame(self):
        output=self.clip(47,48).section(12000)
        self.assertIn('gray>blue',output)
        self.assertNotIn('held@',output)

    def test_quiet(self):
        v=self.clip(0,0)
        self.assertLess(v.frame_count,10)
        self.assertFalse(v.events)
        self.assertIn('low change',v.section(10000))

    def test_limits(self):
        v=self.clip(5,17)
        for b in (0,650,700,1399,1400,2400,6000,66666):
            self.assertLessEqual(len(v.section(b)),b)
        self.assertEqual(rate(dict(duration_s=600,fps=30),4,0),16)
        self.assertEqual(rate(dict(duration_s=7200,fps=30),1,0),8)
        self.assertEqual(rate(dict(duration_s=10,fps=29.97),4,30),29.97)
        self.assertEqual(rate(dict(duration_s=1,fps=2),4,0),4)

    def test_sustained_motion(self):
        v=AdaptiveVisual(30)
        for i in range(300):
            v.probe(np.full((64,64,3),255*(i%2),np.uint8),round(i*1000/30))
        self.assertLess(v.frame_count,200)
        self.assertGreater(v.bursts,0)
        self.assertIn('open',v.section(20000))

    def test_encoded_pulse(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'pulse sample.mp4'
            out=Path(tmp)/'report.txt'
            subprocess.run(['ffmpeg','-loglevel','error','-f','lavfi','-i',
                'color=gray:s=320x180:r=16:d=3','-vf',
                "drawbox=x=30:y=70:w=35:h=28:color=blue:t=fill:enable='eq(n,17)'",
                '-an','-c:v','libx264',str(src)],check=True)
            subprocess.run([sys.executable,str(Path(__file__).with_name('video_signal_sheet.py')),
                str(src),'--out',str(out),'--max-chars','18000'],check=True)
            s=out.read_text(encoding='utf8')
            self.assertIn('near-return',s)
            self.assertIn('gray>blue',s)
            self.assertIn('audio=NO',s)
            self.assertLessEqual(len(s),18000)


if __name__=='__main__':
    unittest.main()
