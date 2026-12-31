"""CPU-only pose pipeline. 17 COCO joints normalized to the source image."""
import ctypes as C
from pathlib import Path
from functools import lru_cache
from collections import deque
import sys
import time
import numpy as np


@lru_cache(maxsize=1)
def native():
    path=Path(__file__).with_name('pose261.dll' if sys.platform=='win32' else 'pose261.so')
    lib=C.CDLL(str(path.resolve()))
    if lib.sc_pose_version()!=261:raise RuntimeError('pose kernel version mismatch')
    d=np.ctypeslib.ndpointer
    xy=d(np.float64,shape=(17,2),flags='C_CONTIGUOUS')
    roi=d(np.float64,shape=(3,),flags='C_CONTIGUOUS')
    I=C.c_int
    lib.sc_crop.argtypes=[d(np.uint8,ndim=3,flags='C_CONTIGUOUS'),I,I,roi,
                         d(np.float32,shape=(1,3,256,256),flags='C_CONTIGUOUS')]
    lib.sc_crop.restype=None
    lib.sc_decode.argtypes=[d(np.float32,shape=(195,),flags='C_CONTIGUOUS'),roi,I,I,
                            d(np.float64,shape=(4,),flags='C_CONTIGUOUS'),xy]
    lib.sc_angles.argtypes=[xy,I,I,d(np.float64,shape=(5,),flags='C_CONTIGUOUS')]
    lib.sc_angles.restype=None
    lib.sc_actions.argtypes=[d(np.float64,ndim=3,flags='C_CONTIGUOUS'),I,I,I]
    return lib


def array(pose):
    a=np.full((17,2),-1.,np.float64)
    for j,p in pose.items():a[j]=p
    return a


def angles(pose,shape):
    a=np.empty(5)
    native().sc_angles(array(pose),shape[1],shape[0],a)
    return {k:v for k,v in zip(('torso from vertical','joint7','joint8','joint13','joint14'),a) if v>-999}


class Skeleton:
    def __init__(self,net):
        self.lib=native()
        self.net=net
        self.input=net.get_inputs()[0].name
        self.tensor=np.empty((1,3,256,256),np.float32)
        self.calls=self.hits=0

    def read(self,frame,box,deadline):
        h,w,channels=frame.shape
        if channels!=3:raise ValueError('BGR required')
        box=np.ascontiguousarray(box,dtype=np.float64)
        x,y,a,b=box*[w,h,w,h]
        if min(a,b)<22:return {}
        for factor,offset in ((1.18,.57),(1.56,.78)):
            if time.monotonic()>=deadline:return {}
            side=max(a,b)*factor
            roi=np.array([x+a*.5-side*.5,y+b*offset-side*.5,side])
            self.lib.sc_crop(np.ascontiguousarray(frame),w,h,roi,self.tensor)
            pred,score=self.net.run(None,{self.input:self.tensor})
            self.calls+=1
            if not score.item()>=.65:continue
            xy=np.empty((17,2))
            count=self.lib.sc_decode(np.ascontiguousarray(pred.reshape(195)),roi,w,h,box,xy)
            if count>=4 and (xy[0,0]>=0 or xy[11,0]>=0 or xy[12,0]>=0 or xy[10,0]>=0 and xy[9,0]>=0):
                self.hits+=1
                return {j:p.copy() for j,p in enumerate(xy) if p[0]>=0}
        return {}


NAMES=('nose','eyeL','eyeR','earL','earR','shoulderL','shoulderR','elbowL','elbowR',
       'wristL','wristR','hipL','hipR','kneeL','kneeR','ankleL','ankleR')
ACTIONS=('head lowered relative to shoulders','left wrist raised above shoulder',
         'right wrist raised above shoulder','left arm extended in image',
         'right arm extended in image','left wrist moved near face','right wrist moved near face')


class Sequences:
    def __init__(self,emit):
        self.emit=emit
        self.reset()

    def reset(self):
        self.history={}
        self.noted={}

    def step(self,t,poses,shape):
        fresh={}
        for i,pose in poses.items():
            if not pose:continue
            q=self.history.get(i,deque(maxlen=6))
            if q and not 0<t-q[-1][0]<=900:q.clear()
            q.append((t,array(pose)))
            fresh[i]=q
            if t-self.noted.get(i,-9999)>=2000:
                coords=' '.join(f'{NAMES[j]}={100*p[0]:.0f},{100*p[1]:.0f}' for j,p in pose.items() if j==0 or j>=5)
                self.emit(t,'skeleton',f'{t} O{i} {coords}')
                self.noted[i]=t
            if len(q)<3:continue
            rows=np.stack([p for _,p in q])
            bits=0
            for start in range(len(rows)-2):
                span=rows[start:]
                if t-q[start][0]>2400:continue
                flags=native().sc_actions(span,len(span),shape[1],shape[0])
                if flags:
                    bits=flags
                    break
            if bits:
                names=', '.join(label for j,label in enumerate(ACTIONS) if bits&(1<<j))
                self.emit(q[start][0],'action',f'{q[start][0]}-{t} O{i}(person) possible {names} ({len(span)} samples)')
                q.clear()
        self.history=fresh
        self.noted={i:s for i,s in self.noted.items() if i in fresh}


def distinct(poses,tracks):
    """When two overlapping crops find one body, prefer the better centered match."""
    candidates=[]
    for i,p in poses.items():
        if not p:continue
        b=tracks[i][1]
        shoulders=[p[j] for j in (5,6) if j in p]
        if not shoulders:continue
        offset=(np.mean(shoulders,axis=0)-b[:2])/np.maximum(b[2:],.001)
        cost=abs(offset[0]-.5)+.35*abs(offset[1]-.3)-.008*len(p)
        candidates.append((cost,i))
    result={}
    for _,i in sorted(candidates):
        p=poses[i]
        for k,q in result.items():
            scale=np.minimum(tracks[i][1][2:],tracks[k][1][2:])
            same=sum(np.linalg.norm((p[j]-q[j])/np.maximum(scale,.001))<.13
                     for j in (0,5,6,11,12) if j in p and j in q)
            if same>=3:break
        else:result[i]=p
    return result


class Interaction:
    """Require repeated proximity in source coordinates within one continuous track."""
    def __init__(self,emit):
        self.emit=emit
        self.reset()

    def reset(self):
        self.last={}

    def step(self,t,poses,tracks,shape):
        current={}
        scale=np.array(shape[::-1])
        for i,p in poses.items():
            if not (5 in p and 6 in p):continue
            width=np.linalg.norm((p[5]-p[6])*scale)
            if width<12:continue
            radius=max(5,min(.28*width,.065*min(shape)))
            for k,(name,box) in tracks.items():
                if k==i:continue
                for j in (0,9,10):
                    if j not in p:continue
                    if name=='person':
                        targets=[poses[k][u] for u in (5,6) if u in poses.get(k,{})]
                        if not targets:continue
                        distance=min(np.linalg.norm((p[j]-v)*scale) for v in targets)
                        label=f'O{k}.shoulder'
                    elif j and name in ('cup','bottle','wine_glass','cell_phone','book','banana','apple','sandwich','toothbrush','remote','sports_ball'):
                        vector=np.maximum(0,np.maximum(box[:2]-p[j],p[j]-box[:2]-box[2:]))
                        distance=np.linalg.norm(vector*scale)
                        label=f'O{k}({name})'
                    else:continue
                    if distance>radius:continue
                    key=(i,j,k)
                    start,last,count,far=self.last.get(key,(t,t,0,False))
                    if t-last>900:start,count,far=t,0,False
                    if name!='person' and 0 in p:
                        face=np.linalg.norm((p[0]-p[j])*scale)/width
                        if count>=2 and far and face<.42:
                            self.emit(start,'action',f'{start}-{t} O{i}(person) possible {name} brought near face ({NAMES[j]} remains near {label})')
                            far=False
                        elif face>.78:far=True
                    current[key]=(start,t,count+1,far)
                    if count==2 and t-start>=400:
                        self.emit(start,'action',f'{start}-{t} O{i}(person).{NAMES[j]} near {label} across 3 samples (2D only)')
        self.last=current
