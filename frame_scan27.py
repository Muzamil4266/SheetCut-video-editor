"""Timestamped native scan. Keep two prior images and a bounded event index."""
from collections import deque
from pathlib import Path
from queue import SimpleQueue,Empty
from threading import Thread
import ctypes as C
import heapq
import re
import sys
import numpy as np


class Times:
    # showinfo runs after scaling, before passthrough rawvideo output.
    pattern=re.compile(rb'\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:')
    def __init__(self,pipe):
        self.q=SimpleQueue()
        self.errors=deque(maxlen=10)
        self.reader=Thread(target=self.drain,args=(pipe,),daemon=True)
        self.reader.start()

    def drain(self,pipe):
        try:
            with pipe:
                for line in pipe:
                    if b'Parsed_showinfo' in line:
                        m=self.pattern.search(line)
                        if m:self.q.put(int(m[2]))
                    else:self.errors.append(line[-300:])
        finally:self.q.put(None)

    def next(self):
        try:value=self.q.get(timeout=5)
        except Empty:raise RuntimeError('FFmpeg timestamp missing; check showinfo support')
        if value is None:raise RuntimeError('FFmpeg returned fewer timestamps than frames')
        return value

    def finish(self,code):
        self.reader.join()
        if code:raise RuntimeError('FFmpeg scan failed: '+b''.join(self.errors).decode('utf8','replace')[-1200:])
        if self.q.get() is not None:raise RuntimeError('Unmatched FFmpeg timestamps')


class FrameScan:
    def __init__(self,w,h):
        path=Path(__file__).with_name('frames27').with_suffix('.dll' if sys.platform=='win32' else '.so')
        self.lib=C.CDLL(str(path.resolve()))
        if self.lib.sc_frame_version()!=270:raise RuntimeError('Wrong frames27 library')
        if not (64<=w<=320 and 64<=h<=320):raise ValueError('Invalid scan dimensions')
        image=np.ctypeslib.ndpointer(np.uint8,shape=(h,w,3),flags='C_CONTIGUOUS')
        self.lib.sc_frame.argtypes=[image,image,image,C.c_int,C.c_int,np.ctypeslib.ndpointer(np.float64,shape=(14,))]
        self.lib.sc_frame.restype=None
        self.w,self.h=w,h
        self.out=np.zeros(14)
        self.a=self.b=None
        self.n=self.moving=self.reversals=self.cuts=0
        self.first=self.ts=None
        self.top=[]
        self.bucket=-1
        self.candidate=None

    def push(self,frame,ts):
        if self.ts is not None and ts<self.ts:raise RuntimeError('Frame timestamps went backwards')
        if self.first is None:self.first=ts
        if self.b is None:self.a=self.b=frame
        self.lib.sc_frame(self.a,self.b,frame,self.w,self.h,self.out)
        mean,area,peak,x,y,back,cells,blocks,dx,dy,r,g,b,calls=self.out
        if calls!=self.n+1:raise RuntimeError("Native frame counter mismatch")
        pulse=self.n>=2 and back>=.0005 and back>=.55*area
        cut=mean>=35 and area>.56 and cells>170
        if blocks>=3:self.moving+=1
        if cut:self.cuts+=1
        if pulse:self.reversals+=1
        if pulse or cut or peak>=24 or blocks>=4:
            stamp=self.ts if pulse else ts
            index=self.n-int(pulse)
            bucket=stamp//250000
            if bucket!=self.bucket:
                self.store()
                self.bucket=bucket
                self.candidate=None
            rank=1000*pulse+400*cut+peak+mean+blocks*.35
            if self.candidate is None or rank>self.candidate[0]:
                kind='one-frame return?' if pulse else ('transition?' if cut else 'change')
                line=f'{stamp/1000:.3f}ms f{index} {kind} area={area*100:.2f}% peakTile={int(x)},{int(y)} RGBdelta={r:+.0f},{g:+.0f},{b:+.0f}'
                if blocks>=3:line+=f' shift={dx:+.1f},{dy:+.1f}px/{int(blocks)}tiles'
                self.candidate=(rank,index,pulse,line+'\n')
        self.a,self.b=self.b,frame
        self.ts=ts
        self.n+=1
        return max(0,round(ts/1000))

    def store(self):
        if self.candidate:
            heapq.heappush(self.top,self.candidate)
            if len(self.top)>4096:heapq.heappop(self.top)
            self.candidate=None

    def targets(self):
        self.store()
        return sorted(e[1] for e in heapq.nlargest(512,self.top) if e[2])

    def summary(self):
        return (f'Decoded={self.n} C++ checks={int(self.out[13])} adjacent pairs={self.n-1} '
                f'size={self.w}x{self.h} firstPTS={self.first/1000:.3f}ms lastPTS={self.ts/1000:.3f}ms '
                f'motionFrames={self.moving} transitionCandidates={self.cuts} returnCandidates={self.reversals}')

    def section(self,cap):
        self.store()
        head='# EVERY FRAME (video stream, source order)\n'+self.summary()+'\n'
        if cap<len(head):return ''
        note=('Selected peaks only. f=zero-based index, tiles 0..15 from top left. Area and mean RGB delta vs previous frame; '
              'return marks the preceding frame, metrics describe its reversal. Shift is mean matched tile motion at scan size. '
              'Candidates are not confirmed cuts or actions. OCR, pose and object inference remain sampled.\n')
        if cap<len(head)+len(note):return head
        left=cap-len(head)-len(note)
        rows=[]
        for _,i,_,line in sorted(self.top,reverse=True):
            if len(line)>left:continue
            left-=len(line)
            rows.append((i,line))
        return head+note+''.join(line for _,line in sorted(rows))
