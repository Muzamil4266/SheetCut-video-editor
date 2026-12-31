import unittest, tempfile, json, wave
import numpy as np
from pathlib import Path
from edit_common import load_transcript
from render_edit_plan import caption_chunks,build_ass
from add_images import load_ass_transcript,place
from image_matcher import match
from native29 import prepare_music,STRIDE

class Pipeline(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)

    def read(self,items,duration):
        p=self.root/'phone.json'
        p.write_text(json.dumps(items))
        return load_transcript(p,duration)

    def test_collapsed(self):
        items=[dict(start=20250,end=30040,text="Hey, hey, what's wrong with you?")]
        items += [dict(start=30040,end=30040,text=t) for t in ('Huh?','Wake up!','Wake up!','Oh, my God!')]
        rows=self.read(items,30040)
        cues=caption_chunks(rows,0,30040,1,4)
        self.assertTrue(all(c['e']>c['s'] for c in cues))
        ass=self.root/'sample.ass'
        ass.write_text(build_ass(360,640,cues,{},[],'Hello'))
        self.assertEqual(' '.join(r['text'] for r in load_ass_transcript(ass)),
                         ' '.join(r['text'] for r in items))
        self.assertEqual(cues[-1]['e'],30040)

    def test_partial(self):
        rows=self.read([dict(start=0,end=2400,text='new city today',
                            words=[dict(word='city',start=840,end=1200)])],2400)
        self.assertEqual([w['s'] for w in rows[0]['words']],[0,840,1200])

    def test_cadence(self):
        records=[]
        for f in ['airplane','airport','aircraft']:
            (self.root/f).touch()
            records.append(dict(file=f,strong=[f]))
        (self.root/'image_index_clean.json').write_text(json.dumps(records))
        tr=[dict(s=t,e=t+500,text='pilot') for t in range(500,60000,5000)]
        picks,n=match(tr,60000,self.root)
        self.assertEqual(n,12)
        self.assertEqual([p['t'] for p in picks],[r['s'] for r in tr])
        self.assertEqual(len({p['file'] for p in picks}),3)

    def test_center(self):
        spot=place(np.zeros((360,640)),[(0,0,210,360),(430,0,640,360)],320,240,'right')
        self.assertEqual(spot[1],'center')

    def test_mix(self):
        rng=np.random.default_rng(42)
        def noise(name,levels):
            a=rng.choice([-1,1],size=(len(levels),48000))*np.array(levels)[:,None]
            with wave.open(str(self.root/name),'wb') as f:
                f.setparams((1,2,48000,0,'NONE','NONE'))
                f.writeframes(np.int16(a*32767).tobytes())
        noise('voice.wav',[.1,.1,0,0,.05,.05])
        noise('bed.wav',[.2,.04,.04,.04,.04,.04])
        (self.root/'list.txt').write_text("file 'voice.wav'\n")
        out=prepare_music(self.root,self.root/'bed.wav',6,{},[dict(start_ms=0,end_ms=2000),
                         dict(start_ms=4000,end_ms=6000)],[(5,6)])
        rms=np.sqrt((np.fromfile(out,np.float32).reshape(-1,STRIDE)**2).mean(1))
        for i,target in [(6,.05),(17,.05),(47,.025)]:
            self.assertAlmostEqual(rms[i]*2**.5,target,delta=.002)
        self.assertGreater(rms[37],rms[47])
        self.assertEqual(rms[50:].max(),0)
