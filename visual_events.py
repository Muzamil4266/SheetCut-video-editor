"""Streaming visual evidence, original milliseconds. No action or identity classifier."""
from pathlib import Path
import ctypes as C
import sys
from collections import deque
import cv2
import numpy as np


def native():
    suffix = '.dll' if sys.platform=='win32' else '.so'
    try:
        lib=C.CDLL(str(Path(__file__).resolve().with_name('sheetcut_core'+suffix)))
        if lib.sheetcut_abi()!=21:
            raise OSError('wrong SheetCut native version')
    except (OSError,AttributeError) as e:
        raise RuntimeError('Build SheetCut core (build_native.cmd on Windows), or use --classic') from e
    p,i=C.c_void_p,C.c_int
    lib.sc_grid.argtypes=[p,p,i,i,p]
    lib.sc_grid.restype=None
    lib.sc_peak.argtypes=[p,i]
    lib.sc_peak.restype=C.c_float
    lib.sc_nearest.argtypes=[p,i,p,i]
    lib.sc_nearest.restype=i
    return lib


def color(bgr):
    b,g,r=map(float,bgr)
    if max(b,g,r)-min(b,g,r)<26:
        return 'dark' if r<60 else ('white' if r>204 else 'gray')
    if b>max(g,r):return 'blue' if r<b*.76 else 'purple'
    if g>r:return 'cyan' if b>g*.75 else 'green'
    if b>r*.65:return 'pink'
    return 'yellow' if g>r*.8 else ('orange' if g>r*.42 else 'red')


class Visual:
    def __init__(self,fps):
        self.lib=native()
        self.fps=fps
        self.prev=None
        self.events=[]
        self.total=0
        self.trails={}
        self.pending=deque()
        self.bank=np.empty((128,16,16,4),np.uint8)
        self.times=np.zeros(128,int)
        self.used=self.ptr=0
        self.last_store=-500
        self.last_return=-3000
        self.last_id=-1
        self.frame_count=self.face_calls=0
        self.last_face=-10000
        self.face=None
        self.busy=False
        self.changed=False
        self.last_local=-10000

    def add(self,event):
        self.events.append(event)
        self.total+=1
        if len(self.events)>=8192:
            # Pairwise thinning preserves temporal coverage and prioritizes rare changes.
            # Keep the recent tail intact for delayed verification.
            self.events=[max(self.events[i:i+2],key=lambda r:r[1]) for i in range(0,8000,2)]+self.events[8000:]

    def remember(self,t,g):
        if t-self.last_store<450:return
        self.last_store=t
        sig=np.empty((16,16,4),np.uint8)
        sig[:,:,:3]=g[:,:,:3]
        sig[:,:,3]=g[:,:,11]*255
        idx=self.lib.sc_nearest(self.bank.ctypes.data,self.used,sig.ctypes.data,sig.size)
        if idx<0:
            idx=self.ptr
            self.bank[idx]=sig
            self.times[idx]=t
            self.ptr=(idx+1)%len(self.times)
            self.used=min(self.used+1,len(self.times))
        elif idx!=self.last_id and t-self.times[idx]>=3500 and t-self.last_return>=2500:
            self.add([t,82,'similar layout to %dms'%self.times[idx]])
            self.last_return=t
        self.last_id=idx

    def settle(self,t,g):
        while self.pending and self.pending[0][0]<=t:
            _,e,y,x,old,new=self.pending.popleft()
            v=g[y,x,:3]
            a=np.abs(old-v).max()
            b=np.abs(new-v).max()
            contrast=np.abs(new-old).max()
            if contrast<10:state='unclear'
            elif b<contrast*.45:state='held';e[1]+=28
            elif a<contrast*.35:state='reverted'
            else:state='evolving'
            e[2]+=' '+state+'@%d'%(t-e[0])
            # Repeated nearby deposits of a similar colour are useful evidence of a
            # path. They do not prove handwriting or identify the source object.
            if state=='held' and len(e)>3:
                self.trails.setdefault(e[3],[]).append((e[0],int(x),int(y)))
                if len(self.trails[e[3]])>2048:
                    del self.trails[e[3]][:512]

    def observe(self,bgr,t):
        h,w=bgr.shape[:2]
        if not (bgr.dtype==np.uint8 and bgr.flags.c_contiguous and bgr.shape==(h,w,3)
                and 16<=w<=4096 and 16<=h<=4096):
            raise ValueError('Expected contiguous BGR8 analysis frame')
        g=np.empty((16,16,12),np.float32)
        old=self.prev if self.prev is not None else bgr
        self.lib.sc_grid(old.ctypes.data,bgr.ctypes.data,w,h,g.ctypes.data)
        self.prev=bgr
        self.frame_count+=1
        self.settle(t,g)
        self.remember(t,g)
        d=g[:,:,3]
        peak=float(d.max())
        area=float(g[:,:,4].mean())
        if peak<3.0:return
        self.busy |= area>.025 or peak>17
        if area>.26:
            if not self.events or t-self.events[-1][0]>=320 or area>.65:
                self.add([t,35+int(area*50),'broad change %d%% pixels'%round(area*100)])
            return
        # Pool fine tiles at two coarser resolutions to distinguish sparse detail from widespread motion.
        p4=self.lib.sc_peak(g.ctypes.data,4)
        p8=self.lib.sc_peak(g.ctypes.data,2)
        active=((d>=3.5)&(g[:,:,4]>=.025)).astype(np.uint8)
        if not active.any():return
        n,labels,stats,_=cv2.connectedComponentsWithStats(active,connectivity=8)
        regions=[]
        for k in range(1,n):
            x,y,ww,hh,count=map(int,stats[k])
            zone=d[y:y+hh,x:x+ww]
            mask=labels[y:y+hh,x:x+ww]==k
            j,i=np.unravel_index(np.argmax(np.where(mask,zone,0)),zone.shape)
            yy,xx=y+j,x+i
            local=d[yy,xx]
            if local<6 and count<2:continue
            regions.append((float(local)+min(count,10),x,y,ww,hh,xx,yy))
        for strength,x,y,ww,hh,xx,yy in sorted(regions,reverse=True)[:2]:
            tile=g[yy,xx]
            before,after=tile[5:8],tile[8:11]
            a,b=color(before),color(after)
            if a==b and t-self.last_local<200:continue
            # Use exact previous tile mean where available for persistence.
            by0,by1=yy*h//16,(yy+1)*h//16
            bx0,bx1=xx*w//16,(xx+1)*w//16
            old_tile=np.array(cv2.mean(old[by0:by1,bx0:bx1])[:3],dtype=np.float32)
            sparse=bool(p4<peak*.55 and p8<peak*.96)
            score=int(min(65,strength))+12*sparse+14*(a!=b)
            info='region=%d,%d,%d,%d peak=%d,%d %s>%s'%(x,y,ww,hh,xx,yy,a,b)
            event=[t,score,info]
            if b not in ('gray','white','dark') and a!=b and ww*hh<=24:
                event.append(b)
            self.add(event)
            self.pending.append((t+340,event,yy,xx,old_tile,tile[:3].copy()))
            self.changed=True
            self.last_local=t

    def detect(self,detector,bgr,gray,t,force):
        if force or self.busy or self.face is None or self.face[0] or t-self.last_face>=1000:
            self.face=detector.detect(bgr,gray)
            self.last_face=t
            self.face_calls+=1
        self.busy=False
        return self.face

    def paths(self):
        for hue,points in self.trails.items():
            path=[]
            for point in points+[None]:
                if path and (point is None or point[0]-path[-1][0]>800 or
                        max(abs(point[j]-path[-1][j]) for j in (1,2))>5 or point[0]-path[0][0]>4000):
                    if len(set((x,y) for _,x,y in path))>=3:
                        coords=' '.join('%d,%d'%(x,y) for _,x,y in path)
                        yield [path[0][0],155,'to %dms %s trail candidate (ordered held tiles): %s'%(path[-1][0],hue,coords)]
                    path=[]
                if point is not None:path.append(point)

    def section(self,budget):
        if not self.events or budget<700:return ''
        intro=('# VISUAL CHANGES (sampled %.2f fps, original ms; observations only)\n'
               'region=x,y,w,h and peak=x,y in 16x16 tiles, origin top left. Colors refer to changed pixels in peak tile. '
               'held/reverted/evolving checks peak tile mean after @delay ms; missing=unchecked. '
               'Layout matches are approximate. STATIC refers to camera; do not infer actions or discard dark screens from flags alone.\n'%self.fps)
        # Keep the strongest observation per time bucket first, then fill spare space.
        paths=list(self.paths())
        events=sorted(self.events+paths,key=lambda e:e[0])
        room=budget-len(intro)-95
        # Use a roughly 400ms temporal bin for weaker evidence on short dense videos.
        slots=max(1,min(room//70,1+self.events[-1][0]//400))
        duration=self.events[-1][0]+1
        best={}
        lines=[]
        for k,(t,score,info,*_) in enumerate(events):
            bucket=t*slots//duration
            if bucket not in best or events[best[bucket]][1]<score:best[bucket]=k
            lines.append('%d %s\n'%(t,info))
        chosen=set(best.values())
        order=sorted(range(len(lines)),key=lambda i:(i in chosen,events[i][1]),reverse=True)
        keep=[]
        for i in order:
            if i not in chosen and events[i][1]<75:continue
            if len(lines[i])<=room:
                keep.append(i)
                room-=len(lines[i])
            if room<15:break
        return intro+'Selected %d of %d candidates\n'%(len(keep),self.total+len(paths))+''.join(lines[i] for i in sorted(keep))
