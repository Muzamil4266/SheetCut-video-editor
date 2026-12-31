"""Source-clock evidence. Native connected components + OpenCV CPU kernels."""
import ctypes as C
import sys, math, re
from pathlib import Path

import cv2
import numpy as np

class Changes:
    def __init__(self,w,h):
        self.w,self.h=w,h
        self.work=np.empty((2,h*w),np.int32)
        self.out=np.empty(44,np.int32)
        dll=Path(__file__).with_name('actions33').with_suffix('.dll' if sys.platform=='win32' else '.so')
        self.step=C.CDLL(str(dll)).sc_actions
        u=np.ctypeslib.ndpointer(np.uint8,3,shape=(h,w,3),flags='C_CONTIGUOUS')
        i=np.ctypeslib.ndpointer(np.int32,1,flags='C_CONTIGUOUS')
        self.step.argtypes=[u,u,C.c_int,C.c_int,i,i,i]
        self.step.restype=None
    def measure(self,a,b):
        self.step(a,b,self.w,self.h,*self.work,self.out)
        return self.out[:8+4*self.out[7]].tolist()

class Outcomes:
    """Only link explicit confirmations in OCR, never bare button labels."""
    def __init__(self,emit):
        self.emit=emit
        self.copy=self.gen=self.read=-100000
        self.last={}
        self.last_paste=self.pdf_visible=self.processing=-100000
    def push(self,t,rows):
        for x,y,s,c in rows:
            if c<.84:continue
            key=re.sub('[^a-z0-9]','',s.lower())
            if key in ('copied','tablecopied','copiedtoclipboard') and t-self.copy>2000:self.copy=t
            if key in ('generatingpdf','converttopdfinprogress'):
                if t-self.pdf_visible>5500:self.gen=t
                self.pdf_visible=t
            if key in ('readingpdf','readingimages','extractingaudio','transcribing'):
                if t-self.processing>4000:self.read=t
                self.processing=t
            if key in ('tablepasted','pasted','imagepasted'):
                if t-self.last_paste<1800 and self.copy<self.last_paste:continue
                self.last_paste=t
                name=key.replace('pasted',' pasted').strip()
                start=self.copy if t-self.copy<10000 else t
                self.add(start,t,('copy confirmation then ' if start<t else '')+name)
                self.copy=-100000
            if key in ('pdfsaved','sharing1file','filesaved') and t-self.gen<12000:
                self.add(self.gen,t,'PDF generation then '+('share panel (send unknown)' if 'sharing' in key else 'save confirmation'))
                self.gen=-100000
            if key in ('transcriptionfinished','ocrcomplete') and t-self.read<60000:
                self.add(self.read,t,'processing then completion message')
                self.read=-100000
    def add(self,a,b,label):
        if b-self.last.get(label,-100000)>3000:
            self.emit(a,'action',f'{a}-{b}ms OCR sequence: {label}')
            self.last[label]=b

def movement(a,b):
    # LK, robust similarity fit and secondary motion all use native OpenCV.
    p=cv2.goodFeaturesToTrack(a,130,.012,5)
    if p is None or len(p)<7:return []
    q,ok,err=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(17,17),maxLevel=3)
    v=(ok[:,0]>0)&(err[:,0]<27)
    p,q=p[v,0],q[v,0]
    result=[]
    h,w=a.shape
    for i in range(2):
        if len(p)<7:break
        m,mask=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2,maxIters=70)
        if m is None:break
        use=mask.ravel()>0
        count=int(use.sum())
        if count<max(6,len(p)*.26):break
        x,y,W,H=cv2.boundingRect(p[use])
        broad=W>.53*w and H>.46*h and count>.5*len(p) and i==0
        dx,dy=np.median(q[use]-p[use],axis=0)
        scale=math.hypot(m[0,0],m[1,0])
        angle=math.degrees(math.atan2(m[1,0],m[0,0]))
        if W*H>w*h*.009 and .45<scale<2 and abs(angle)<60:
            result.append(('broad' if broad else 'region',float(dx/w),float(dy/h),scale,angle,count))
        p,q=p[~use],q[~use]
    return result

def handles(b):
    # Three similarly sized saturated controls at rectangle corners.
    mask=cv2.inRange(cv2.cvtColor(b,cv2.COLOR_BGR2HSV),(0,100,150),(179,255,255))
    stats=cv2.connectedComponentsWithStats(mask)[2][1:]
    if not len(stats):return
    x,y,w,h,n=stats.T
    valid=(w>=5)&(h>=5)&(w<=23)&(h<=23)&(abs(w-h)<=4)&(n>w*h*.38)
    points=[(int(X+W//2),int(Y+H//2),int(W+H)) for X,Y,W,H,N in stats[valid][:18]]
    for X,Y,S in points:
        for u,v,r in points:
            if u-X<22 or abs(v-Y)>4 or abs(S-r)>7:continue
            for j,k,l in points:
                if abs(j-u)<=4 and k-v>20 and abs(l-r)<=7:
                    return X,Y,u,k

class Actions(Changes):
    def __init__(self,w,h):
        super().__init__(w,h)
        self.prev=self.gray=self.box=self.pair=self.dot=None
        self.events=[]
        self.runs={}
        self.time=self.still=None
        self.ink=None
        self.track=0
        self.grid=self.pending=None
        self.next_grid=0
        self.scale_seen=-10000
        self.boxes=[]
    def event(self,a,b,rank,msg):
        self.events.append((a,b,rank,msg))
        if len(self.events)>6000:
            self.events=sorted(sorted(self.events,key=lambda x:-x[2])[:4000])
    def run(self,key,a,b,value=1,gap=380):
        row=self.runs.get(key)
        if row is None or a-row[1]>gap:
            self.close(key)
            row=self.runs[key]=[a,b,0,0.]
        row[1]=b
        row[2]+=1
        row[3]+=value
    def close(self,key):
        row=self.runs.pop(key,None)
        if not row:return
        a,b,n,v=row[:4]
        if key=='colour added':
            if n>=4 and b-a>=400 and v>self.w*self.h*.003:
                x,y,r,d=row[4:]
                if min(r-x,d-y)<max(6,min(self.w,self.h)*.05) or max(r-x,d-y)>6*min(r-x,d-y):
                    self.event(a,b,5,'narrow colour extension, possible progress bar or straight line')
                    return
                self.ink=(a,b,v)
                self.event(a,b,6,'progressive colour addition, possible drawing')
        elif key=='colour removed':
            if self.ink and 0<=a-self.ink[1]<4500 and v>.18*self.ink[2]:
                self.event(self.ink[0],b,10,f'colour built up then removed at {a}ms, possible draw then erase')
                self.ink=None
            elif n>=4:self.event(a,b,4,'progressive colour removal')
        elif key.startswith('scale'):
            if abs(v)>.11:self.event(a,b,6,f'{key} {math.exp(max(-5,min(5,v))):.2f}x estimated')
        elif key.startswith('turn'):
            if abs(v)>9 and n>=2:self.event(a,b,4,f'{key} {v:+.0f} degrees')
        elif key.startswith('marker'):
            if abs(v)>9 and n>=2:self.event(a,b,8,key+' (possible pinch)')
        elif key.startswith('R'):
            if n>=2:self.event(a,b,9,key)
        elif n>=2 and v>.055:self.event(a,b,3,key)
    def finish_dot(self):
        if not self.dot:return
        a,b,x,y,u,v,n,moved=self.dot
        if moved and n>=2 and b-a<=3500:
            kind='drag' if math.hypot(x-u,y-v)>12 else ('hold' if b-a>=550 else 'tap')
            self.event(a,b,2,f'{kind}? round marker {round(100*x/self.w)},{round(100*y/self.h)}% to {round(100*u/self.w)},{round(100*v/self.h)}%')
        self.dot=None
    def push(self,t,b):
        if self.time is None:
            self.prev=b;self.time=self.still=t
            self.gray=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
            return
        if t-self.time<90:return
        a=self.time
        self.time=t
        plus,minus,delta,x,y,r,d,k,*points=self.measure(self.prev,b)
        self.prev=b
        area=self.w*self.h
        gray=cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)
        old,self.gray=self.gray,gray
        for key in list(self.runs):
            if a-self.runs[key][1]>460:self.close(key)
        if delta>area*.004:
            if a-self.still>=4000:self.event(self.still,a,5,'low visual change, check for waiting or reading before shortening')
            self.still=t
        if delta>area*.52 or t-a>800:
            for key in list(self.runs):self.close(key)
            self.ink=self.pair=self.box=self.dot=None
            self.grid=self.pending=None
            self.boxes.clear()
            return
        if delta<area*.045:
            if plus>max(10,minus*4,delta*.24):
                self.run('colour added',a,t,plus,600)
                row=self.runs['colour added']
                left,top,right,bottom=self.out[40:44].tolist()
                if len(row)==4:row.extend([left,top,right,bottom])
                else:row[4:]=[min(left,row[4]),min(top,row[5]),max(right,row[6]),max(bottom,row[7])]
            if minus>max(10,plus*4,delta*.24):
                self.close('colour added')
                self.run('colour removed',a,t,minus)
        if t>=self.next_grid:
            self.next_grid=t+190
            g=grid(b)
            if g and self.pending and len(g[0])==len(self.pending[0]) and max(abs(i-j) for i,j in zip(g[0],self.pending[0]))<4:
                if self.grid:
                    z,(rows,cols)=self.grid
                    y,c=g
                    if t-z<1800 and abs(y[0]-rows[0])<6 and abs(c[0]-cols[0])<9:
                        if len(rows)!=len(y):
                            self.event(z,t,7,f'grid horizontal lines {len(rows)} to {len(y)}, visible rows changed or clipped')
                        elif max(abs(u-v) for u,v in zip(y,rows))>=9:
                            self.event(z,t,7,'grid spacing changed, possible row resize')
                        elif len(cols)==len(c) and max(abs(u-v) for u,v in zip(c,cols))>10:
                            self.event(z,t,6,'grid columns shifted')
                self.grid=t,g
            self.pending=g
        if delta>area*.009:
            for extent,dx,dy,s,ang,n in movement(old,gray):
                if abs(s-1)>.035:
                    self.scale_seen=t
                    self.run('scale '+extent+(' up' if s>1 else ' down'),a,t,math.log(s))
                elif abs(ang)>2.2:self.run('turn '+extent,a,t,ang)
                elif max(abs(dx),abs(dy))>.018:
                    way=('right' if dx>0 else 'left') if abs(dx)>abs(dy) else ('down' if dy>0 else 'up')
                    self.run(extent+' motion '+way,a,t,max(abs(dx),abs(dy)))
        dots=[points[i:i+4] for i in range(0,4*k,4)]
        if k==2 and abs(dots[0][2]-dots[1][2])<=3:
            distance=math.dist(dots[0][:2],dots[1][:2])
            if self.pair and t-self.pair[0]<220 and min(p[3] for p in dots)>2:
                diff=distance-self.pair[1]
                if 2<abs(diff)<60:self.run('markers '+('apart' if diff>0 else 'together'),a,t,diff)
            if min(p[3] for p in dots)>3 and t-self.scale_seen<400 and (not self.pair or t-self.pair[0]>600):
                self.event(max(0,t-400),t,8,'two round markers with scale change, possible pinch zoom')
            self.pair=t,distance
        if k==1:
            u,v,size,m=dots[0]
            if self.dot and math.dist(self.dot[4:6],(u,v))>55:self.finish_dot()
            if not self.dot:self.dot=[t,t,u,v,u,v,1,m>8]
            else:
                self.dot[1]=t
                self.dot[4:6]=u,v
                self.dot[6]+=1
        else:self.finish_dot()
        if delta<15:
            if self.box:self.box=(t,*self.box[1:])
            return
        box=handles(b)
        if box:
            x,y,r,d=box
            if self.box and t-self.box[0]<650:
                _,X,Y,R,D,idx=self.box
                change=max(abs(x-X),abs(y-Y),abs(r-R),abs(d-D))
                if change<65 and change>=3:
                    scale=math.sqrt((r-x)*(d-y)/((R-X)*(D-Y)))
                    kind=('enlarge' if scale>1 else 'shrink') if abs(scale-1)>.035 else 'move'
                    self.run(f'R{idx} selected rectangle {kind}?',a,t)
                elif change>=65:self.box=None
            else:self.box=None
            if not self.box:
                match=next((i for T,B,i in reversed(self.boxes) if t-T<12000 and math.dist(B,box)<16),None)
                if not match:self.track+=1
                idx=match or self.track
            self.box=t,x,y,r,d,idx
            self.boxes=[row for row in self.boxes if row[2]!=idx][-15:]+[(t,box,idx)]
    def section(self,cap):
        for key in list(self.runs):self.close(key)
        self.finish_dot()
        if self.time is not None and self.time-self.still>=4000:
            self.event(self.still,self.time,5,'low visual change to end')
            self.still=self.time
        head='# VISUAL CHANGES 3.3 | source ms, sampled estimates. R = selection candidate. Motion is screen-relative. Markers may be graphics. Verify gestures and subjects.\n'
        room=cap-len(head)
        rows=[]
        used=set()
        for a,b,rank,msg in sorted(self.events,key=lambda e:(-e[2],e[0])):
            if rank<5 and (a//2000,rank) in used:continue
            line=f'{a}-{b} {msg}\n'
            if len(line)<=room:
                rows.append((a,line))
                room-=len(line)
                used.add((a//2000,rank))
        return head+''.join(x for _,x in sorted(rows)) if rows else ''

def grid(b):
    """Track thin, widely spanning aligned lines. Ignore broad colour fills."""
    h,w=b.shape[:2]
    m=cv2.cvtColor(b,cv2.COLOR_BGR2HSV)
    ink=cv2.inRange(m,(0,46,36),(179,255,255))
    def bands(profile,threshold):
        spans=np.flatnonzero(np.diff(np.r_[0,(profile>=threshold).astype(np.int8),0]))
        return tuple(int((u+v)//2) for u,v in zip(spans[::2],spans[1::2]) if v-u<=6)
    rows=bands(cv2.reduce(ink,1,cv2.REDUCE_SUM,dtype=cv2.CV_32S).ravel(),w*255*.48)
    if not 4<=len(rows)<=23 or rows[-1]-rows[0]<h*.12:return
    cols=bands(cv2.reduce(ink[rows[0]:rows[-1]],0,cv2.REDUCE_SUM,dtype=cv2.CV_32S).ravel(),(rows[-1]-rows[0])*255*.59)
    if 3<=len(cols)<=20:return rows,cols
