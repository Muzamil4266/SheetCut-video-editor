import unittest,wave,tempfile
from pathlib import Path
import numpy as np
from timing30 import scan,realign
from speech28 import prepare
from render_edit_plan import shifted_transcript,caption_chunks
from image_matcher import timed_words


class Alignment(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.wav=Path(folder.name)/'voice.wav'
        rng=np.random.default_rng(17)
        data=np.zeros(16*16000,dtype='<i2')
        for a,b in [(0,3),(4,7),(8,11),(13,15)]:
            data[a*16000:b*16000]=rng.integers(-9000,9000,(b-a)*16000)
        with wave.open(str(self.wav),'wb') as out:
            out.setparams((1,2,16000,0,'NONE','NONE'))
            out.writeframes(data.tobytes())

    def test_native_pauses(self):
        self.assertEqual(list(scan(self.wav)),[(3000,4000),(7000,8000),(11000,13000),(15000,16000)])

    def test_burst_and_gap(self):
        source=[dict(s=a,e=b,text='word '*12) for a,b in [(0,10000),(10000,10500),(10500,11000)]]
        report=[]
        rows=prepare(source,self.wav,True,report)
        self.assertEqual([r['s'] for r in rows],[0,4000,8000])
        self.assertEqual(source[1]['s'],10000)
        self.assertTrue(any('possible missing' in s for s in report))
        self.assertEqual(len(caption_chunks(rows,0,16000,1,4)),36)
        self.assertEqual(timed_words(rows[1])[0][0],4000)
        out=shifted_transcript(rows,dict(start_ms=3000,end_ms=7500,speed=2),100,2250)
        self.assertEqual(out[0]['words'][0]['start_ms'],600)

    def test_trusted_words(self):
        row=dict(s=100,e=200,text='a b c d',words=[dict(w=t,s=100+i*25,e=125+i*25) for i,t in enumerate('abcd')])
        self.assertEqual(prepare([row],self.wav,True),[row])
        c=caption_chunks([row],0,1000,1,4,10)
        self.assertEqual(c[0]['words'][0][0],'a b c d')
        self.assertGreaterEqual(c[0]['e']-c[0]['s'],100)

    def test_quiet_no_false_gap(self):
        notes=[]
        realign([dict(s=0,e=15000,text="long take")],scan(self.wav),notes)
        self.assertFalse(any('possible missing' in n for n in notes))

    def test_no_audio(self):
        rows=[dict(s=0,e=4000,text='a b c d'),dict(s=4000,e=4330,text='e f g h')]
        result=prepare(rows,'silent.mp4',False)
        self.assertEqual(result[1]['s'],2165)
        self.assertEqual(len(caption_chunks(result,0,4330,1,4)),8)
