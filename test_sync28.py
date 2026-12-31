import json
from pathlib import Path
import os,subprocess,sys,tempfile,unittest
from unittest.mock import patch
import cv2
import numpy as np
from edit_common import load_transcript
from speech28 import prepare
from render_edit_plan import caption_chunks,build_ass,shifted_transcript
from add_images import place,load_ass_transcript
from image_matcher import match


def line(terms):
    return {'s':terms[0][1],'e':terms[-1][2],'text':' '.join(w for w,a,b in terms),
            'words':[dict(w=w,s=a,e=b) for w,a,b in terms]}


class Sync(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.row=line([('a',500,620),('light',660,800),('bulb',800,1100),('city',6000,6600)])
        self.cues=caption_chunks([self.row],0,10000,1.,4)
        self.ass=self.root/'test.ass'
        self.ass.write_text(build_ass(640,360,self.cues,dict(position='top'),[],'sample'),encoding='utf8')

    def library(self):
        for name,color in [('lamp',(0,0,245)),('town',(0,235,0)),('bad',(250,0,0))]:
            cv2.imwrite(str(self.root/(name+'.jpg')),np.full((240,340,3),color,np.uint8))
        rows=[dict(file='lamp.jpg',usable=True,strong=['light bulb','light','bulb'],weak=['ethics']),
              dict(file='town.jpg',usable=True,strong=['city','sunset']),
              dict(file='bad.jpg',usable=False,strong=['fire'])]
        (self.root/'image_index_clean.json').write_text(json.dumps(rows))

    def test_sync(self):
        self.assertEqual([(x['s'],x['e']) for x in self.cues],[(500,660),(660,800),(800,1100),(6000,6600)])
        self.assertEqual([r['text'] for r in load_ass_transcript(self.ass)],['a','light','bulb','city'])
        self.assertIn(',2,38,38,36,1',self.ass.read_text())

    def test_clip(self):
        clip=dict(start_ms=600,end_ms=1800,speed=2.)
        out=shifted_transcript([self.row],clip,1200,600)
        self.assertEqual(out[0]['text'],'light bulb')
        self.assertEqual(out[0]['words'][0]['start_ms'],1230)
        self.assertEqual(shifted_transcript([self.row],dict(clip,mute_audio=True),0,600),[])

    def test_pauses(self):
        with patch('speech28.pauses',return_value=[(0,400),(950,2000),(2600,3000)]):
            row=prepare([dict(s=0,e=3000,text='cup book')],'dummy',True)[0]
        self.assertEqual([(w['s'],w['e']) for w in row['words']],[(400,950),(2000,2600)])

    def test_matching(self):
        self.library()
        found,_=match([self.row],10000,self.root)
        self.assertEqual([(c['file'],c['t']) for c in found],[('lamp.jpg',660),('town.jpg',6000)])
        self.assertEqual(match([line([('fire',100,300),('ethics',600,900)])],5000,self.root)[0],[])
        (self.root/'blocked.txt').write_text('lamp.jpg')
        self.assertEqual(len(match([self.row],10000,self.root)[0]),1)

    def test_face(self):
        for h,w in ((360,640),(640,360)):
            scene=np.zeros((h,w))
            pos=place(scene,[(0,0,w*.5,h)],400,300,None)
            self.assertEqual(pos[1],'right')
            self.assertLessEqual(pos[3]+pos[5],.69*h)
            self.assertLess(pos[4],.4*w)
            self.assertIsNone(place(scene,[(0,0,w,h)],300,200,None))

    def test_render(self):
        self.library()
        subprocess.run(['ffmpeg','-v','error','-f','lavfi','-i','color=c=black:s=640x360:r=25:d=10',
                        '-f','lavfi','-i','anullsrc=r=48000:cl=stereo:d=10','-c:v','libx264','-c:a','aac','test.mp4'],
                       check=True,cwd=self.root)
        subprocess.run([sys.executable,str(Path(__file__).resolve().with_name('add_images.py')),'test.mp4',
                        '--folder',str(self.root),'--ass',str(self.ass)],cwd=self.root,
                       env=dict(os.environ,SHEETCUT_GUI='1'),check=True)
        cap=cv2.VideoCapture(str(self.root/'test_images.mp4'))
        idx=0
        while True:
            ok,f=cap.read()
            if not ok:break
            t=idx*40
            if idx==0:print('Rendered',f.shape)
            self.assertEqual(bool(f[260:].max()>110),500<=t<1100 or 6000<=t<6600,t)
            self.assertEqual(bool(f[:250,:240,2].max()>140),660<=t<2660,t)
            self.assertEqual(bool(f[:250,400:,1].max()>140),6000<=t<8000,t)
            self.assertLess(f[:250,260:380].max(),50)
            idx+=1
        cap.release()
        self.assertEqual(idx,250)

    def test_phone_words(self):
        src=self.root/'phone.json'
        src.write_text(json.dumps([{'start_ms':300,'end_ms':2100,'text':'a city',
            'words':[{'word':'a','start_ms':450,'end_ms':520},
                     {'word':'city','start_ms':1812,'end_ms':2050}]}]))
        cues=caption_chunks(load_transcript(src,5000),0,5000,1,4)
        self.assertEqual([(c['s'],c['e']) for c in cues],[(450,520),(1820,2050)])

    def test_cross_segment_match(self):
        self.library()
        picks,_=match([line([('light',2010,2300)]),line([('bulb',2310,2700)])],5000,self.root)
        self.assertEqual(picks[0]['t'],2010)
        self.assertEqual(picks[0]['word'],'light bulb')

    def test_index_scale(self):
        self.library()
        index=self.root/'image_index_clean.json'
        rows=json.loads(index.read_text())
        for i in range(997):
            filename=f'fixture{i}.jpg'
            (self.root/filename).touch()
            rows.append(dict(file=filename,strong=['random'+str(i)],usable=True,weak=['lamp']))
        index.write_text(json.dumps(rows))
        picks,_=match([self.row],10000,self.root)
        self.assertEqual([p['file'] for p in picks],['lamp.jpg','town.jpg'])
