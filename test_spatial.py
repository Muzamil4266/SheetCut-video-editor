"""Run python test_spatial.py from this folder. No user media needed."""
import unittest
from pathlib import Path
import subprocess, tempfile, sys
import numpy as np
from visual_events import Visual


class SpatialTests(unittest.TestCase):
    def test_flat(self):
        v=Visual(8)
        for i in range(50):
            v.observe(np.zeros((64,148,3),np.uint8),125*i)
        self.assertFalse(v.events)

    def test_revert_and_hold(self):
        gray=np.full((160,160,3),100,np.uint8)
        blue=gray.copy()
        blue[100:110,20:30]=(240,100,30)
        for final,expected in [(gray,'reverted'),(blue,'held')]:
            v=Visual(8)
            for j,f in enumerate([gray,blue,final,final,final]):
                v.observe(f,j*125)
            self.assertIn('gray>blue '+expected,v.events[0][2])
            self.assertIn('peak=2,10',v.events[0][2])

    def test_return(self):
        v=Visual(8)
        for i in range(40):
            v.observe(np.full((80,80,3),100 if 4<=i<32 else 0,np.uint8),i*125)
        self.assertIn('similar layout to 0ms',v.section(3000))

    def test_cap(self):
        v=Visual(8)
        for j in range(18000): v.add([j*125,j%115,'local evidence '*4])
        self.assertLess(len(v.events),8192)
        for budget in [0,699,700,1000,12000,66666]:
            self.assertLessEqual(len(v.section(budget)),budget)

    def test_silent_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'silent.mp4'
            out=Path(tmp)/'sheet.txt'
            subprocess.run(['ffmpeg','-loglevel','error','-f','lavfi','-i',
                'color=gray:s=320x180:r=24:d=4','-vf',
                "drawbox=x=30:y=70:w=35:h=28:color=blue:t=fill:enable='gte(t,1)'",
                '-an','-c:v','libx264',str(src)],check=True)
            cmd=[sys.executable,str(Path(__file__).with_name('video_signal_sheet.py')),str(src),'--out',str(out)]
            subprocess.run(cmd,check=True)
            txt=out.read_text(encoding='utf8')
            self.assertIn('cap=200000chars',txt)
            self.assertIn('audio=NO',txt)
            self.assertIn('gray>blue held',txt)
            subprocess.run(cmd+['--classic','--max-chars','12000'],check=True)
            txt=out.read_text(encoding='utf8')
            self.assertNotIn('# VISUAL CHANGES',txt)
            self.assertLessEqual(len(txt),12000)


if __name__=='__main__':
    unittest.main()
