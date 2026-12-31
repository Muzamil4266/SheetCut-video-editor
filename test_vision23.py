"""Run with python -m unittest test_spatial test_temporal test_vision23"""
from pathlib import Path
import tempfile
import time
import sys
import subprocess
import unittest
import json
from unittest.mock import patch
import numpy as np
import cv2
from vision23 import Reader, Detector, Tracker, TextHistory, LABELS
from recognition23 import pack, recognize


class Tests23(unittest.TestCase):
    def test_recognizer_cache(self):
        r=Reader()
        frame=np.full((360,640,3),240,np.uint8)
        cv2.putText(frame,'SheetCut 42',(75,180),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,0),4,cv2.LINE_AA)
        text=r.read(frame,time.monotonic()+10)
        self.assertTrue(any('42' in x[2] for x in text),text)
        r.read(frame,time.monotonic()+10)
        self.assertGreater(r.hits,0)

    def test_numbers(self):
        log=[]
        h=TextHistory()
        for t,v in enumerate(['Saved 20%','Saved 20%','Saved 25%']):
            h.push(t*500,[(10,10,v,.98)],lambda *r:log.append(r))
        self.assertEqual(len(log),2)
        self.assertIn('prior="Saved 20%"',log[1][2])

    def test_blank(self):
        self.assertEqual(len(LABELS),80)
        self.assertFalse(Detector().detect(np.zeros((240,320,3),np.uint8)))

    def test_track_and_reset(self):
        results=[]
        tracker=Tracker(lambda *args:results.append(args))
        for i in range(2):
            for t in (0,500,1000):
                tracker.update(t+i*2000,[('car',.85,np.array([.2+t*.00008,.3,.2,.2]))])
            tracker.reset()
        self.assertEqual(len(results),2)
        self.assertIn('O1 car',results[0][2])
        self.assertIn('O2 car',results[1][2])
        self.assertIn('+8.0',results[0][2])

    def test_single_detection(self):
        events=[]
        tr=Tracker(lambda *x:events.append(x))
        tr.update(0,[('dog',.8,np.array([.1,.1,.3,.3]))])
        tr.reset()
        self.assertFalse(events)

    def test_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'log'
            p.write_text(''.join(json.dumps([i,'text',str(i)+' X'*40])+'\n' for i in range(10000)))
            for cap in (300,1000,10000,50000):
                self.assertLessEqual(len(pack(p,'ok',cap)),cap)
        with patch('recognition23.subprocess.run') as run:
            self.assertIn('skipped',recognize('no',{},True,True,time.monotonic(),2000))
            run.assert_not_called()

    def test_timeout(self):
        with patch('recognition23.subprocess.run',side_effect=subprocess.TimeoutExpired('worker',3)):
            result=recognize('no',dict(fps=24,duration_ms=3000),True,True,time.monotonic()+3,3000)
            self.assertIn('partial: time limit',result)

    def test_silent_text_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'silent test.avi'
            video=cv2.VideoWriter(str(src),cv2.VideoWriter_fourcc(*'MJPG'),12,(640,360))
            self.assertTrue(video.isOpened())
            for n in range(96):
                f=np.zeros((360,640,3),np.uint8)
                cv2.putText(f,'Progress '+('25' if n<48 else '75')+'%',(60,180),
                            cv2.FONT_HERSHEY_SIMPLEX,1.7,(255,255,255),3,cv2.LINE_AA)
                video.write(f)
            video.release()
            out=Path(tmp)/'out.txt'
            cmd=[sys.executable,str(Path(__file__).with_name('video_signal_sheet.py')),str(src),'--out',str(out)]
            subprocess.run(cmd,check=True)
            sheet=out.read_text(encoding='utf8')
            self.assertIn('audio=NO',sheet)
            self.assertIn('# SCREEN TEXT',sheet)
            ocr=sheet.split('# SCREEN TEXT')[1].split('# SHOTS')[0]
            self.assertIn('25%',ocr)
            self.assertIn('75%',ocr)
            self.assertLessEqual(len(sheet),200000)
