"""Repeatable input fixtures. No network, artwork or external video files."""
import unittest
from pathlib import Path
import subprocess,sys,tempfile
import numpy as np
import cv2
from events24 import MotionEvents,Relations,fit
from vision23 import Tracker


def frames(kind):
    base=np.random.default_rng(100).integers(0,255,(180,320,3),dtype=np.uint8)
    for i in range(24):
        f=np.zeros((180,320,3),np.uint8)
        if kind=='pan':
            f=np.roll(base,i*3,axis=1)
        elif kind=='approach':
            step=min(i,23-i)*9
            cv2.circle(f,(32+step,75),14,(255,200,120),-1)
            cv2.rectangle(f,(264-step,69),(285-step,95),(25,210,210),-1)
        elif kind=='parallel':
            for y in [25,104]:
                f[y:y+22,30+8*i:55+8*i]=225
        elif kind=='reverse':
            x=20+min(i,23-i)*14
            cv2.fillConvexPoly(f,np.int32([(x,40),(x+22,59),(x+2,80),(x-5,62)]),(230,110,200))
        elif kind=='flash' and i==7:f[:]=255
        yield f


def analyze(kind):
    engine=MotionEvents()
    for j,f in enumerate(frames(kind)):engine.update(f,j*250)
    engine.finish()
    return engine.section(15000)


class Events24(unittest.TestCase):
    def test_approach(self):
        s=analyze('approach')
        self.assertIn('closing',s)
        self.assertIn('separating',s)

        self.assertNotIn('R3',s)

    def test_sequences_respect_cuts(self):
        from types import SimpleNamespace
        from events24 import episodes
        v=SimpleNamespace(motion=SimpleNamespace(rows=[(900,'turn','turn'),(1100,'global','drift')]),events=[],paths=lambda:[])
        shots=[dict(start_ms=0,cont=False),dict(start_ms=1000,cont=False)]
        self.assertEqual(episodes(v,shots,3000),'')
        shots[1]['cont']=True
        self.assertIn('900 turn',episodes(v,shots,3000))

    def test_parallel(self):
        self.assertIn('similar image motion',analyze('parallel'))

    def test_turn(self):
        self.assertIn('possible reversal',analyze('reverse'))

    def test_global_translation(self):
        s=analyze('pan')
        self.assertIn('broad image drift',s)
        self.assertNotIn(' net=',s)

    def test_still_and_flash(self):
        for kind in ('static','flash'):
            self.assertEqual(analyze(kind),'')

    def test_scene_reset(self):
        e=MotionEvents()
        for j,f in enumerate(frames('parallel')):
            e.update(f,250*j,cut=j==12)
        e.finish()
        self.assertTrue(e.rows)
        for s,_,row in e.rows:
            t=int(row.split()[0].split('-')[1])
            self.assertFalse(s<3000<=t)

    def test_named_pairs(self):
        log=[]
        tracker=Tracker(lambda *r:log.append(r))
        for i in range(4):
            tracker.update(i*500,[('dog',.85,np.array([.06+.06*i,.1,.15,.1])),
                                  ('person',.9,np.array([.65-.06*i,.1,.1,.3]))])
        tracker.reset()
        self.assertTrue(any('O1(dog) + O2(person): closing' in r[2] for r in log))

    def test_no_invented_pairs(self):
        r=Relations(lambda *args:self.fail(args))
        for i in range(6):
            r.update(1000*i,[(str(i%2),(.1,.1,.2,.2))])

    def test_cap(self):
        rows=[(i,'path',str(i)+'X'*80) for i in range(8000)]
        for n in (0,80,200,4000,16000):self.assertLessEqual(len(fit(rows,n)),n)

    def test_encoded_silent_no_models_for_recognition(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'silent shapes.avi'
            w=cv2.VideoWriter(str(src),cv2.VideoWriter_fourcc(*'MJPG'),12,(320,180))
            self.assertTrue(w.isOpened())
            for f in frames('approach'):
                for i in range(3):w.write(f)
            w.release()
            out=Path(tmp)/'out.txt'
            subprocess.run([sys.executable,str(Path(__file__).with_name('video_signal_sheet.py')),
                            str(src),'--out',str(out),'--no-objects','--no-ocr'],check=True)
            s=out.read_text(encoding='utf8')
            self.assertIn('audio=NO',s)
            self.assertIn('closing',s)
            self.assertIn('separating',s)
            self.assertNotIn('# SCREEN TEXT',s)


if __name__=='__main__':unittest.main()
