"""Offline, shot-local motion and interaction evidence. Units are fractions of image axes."""
from collections import deque
from itertools import combinations
import math
import cv2
import numpy as np


def camera(prev, gray, boxes=()):
    """Reject poorly distributed flow and foreground-dominated fits."""
    if prev is None or prev.shape != gray.shape:
        return None
    h,w=gray.shape
    mask=np.full_like(gray,255)
    for box in boxes:
        x,y,a,b=np.rint(box*[w,h,w,h]).astype(int)
        mask[y:y+b,x:x+a]=0
    p=cv2.goodFeaturesToTrack(prev,140,.012,6,mask=mask)
    if p is None or len(p)<12:
        return None
    q,s,e=cv2.calcOpticalFlowPyrLK(prev,gray,p,None,winSize=(19,19),maxLevel=3)
    good=(s.ravel()>0)&(e.ravel()<22)
    if good.sum()<12:return None
    p,q=p[good,0],q[good,0]
    m,inside=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=2.3)
    if m is None or inside.sum()<max(10,.65*len(p)):return None
    a=p[inside.ravel()>0]
    if np.any(np.ptp(a,axis=0)<[.45*w,.4*h]):return None
    if not .80<math.hypot(*m[0,:2])<1.25:return None
    return m


def residual(m,shape,p,q):
    scale=np.array(shape[::-1])
    return q-(m[:,:2]@(p*scale)+m[:,2])/scale


def refine(detector,frame,dets,tick):
    """One alternating overlapping native-resolution tile. Ignore clipped edges."""
    h,w=frame.shape[:2]
    if min(h,w)<240:return dets
    side=min(min(w,h),round(max(h,w)*.66))
    x=(w-side)*(tick%2) if w>=h else (w-side)//2
    y=(h-side)*((tick+1)%2) if h>w else (h-side)//2
    out=list(dets)
    for label,score,b in detector.detect(frame[y:y+side,x:x+side]):
        if label=='person' or score<.55 or min(*b[:2],*(1-b[:2]-b[2:]))<.012:continue
        box=(b*side+[x,y,0,0])/[w,h,w,h]
        if box[2]*box[3]>.18:continue
        if any(name==label and np.all(abs(other[:2]+other[2:]/2-box[:2]-box[2:]/2)
                                     <(other[2:]+box[2:])*.5) for name,_,other in out):continue
        out.append((label,score,box))
    return out[:20]


def face_points(net,frame):
    h,w=frame.shape[:2]
    scale=min(1,416/max(h,w))
    im=cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))))
    h,w=im.shape[:2]
    net.setInputSize((w,h))
    _,rows=net.detect(im)
    if rows is None:return []
    result=[]
    for f in rows[:8]:
        if f[2]<16 or f[3]<16:continue
        angle=math.degrees(math.atan2(float(f[7]-f[5]),float(f[6]-f[4])))
        result.append(((f[:2]+f[2:4]*.5)/[w,h],(f[10:12]+f[12:14])/[2*w,2*h],angle))
    return result


def body_points(net,frame,box):
    """Optional MoveNet SinglePose Lightning ONNX. Square padded person crop."""
    h,w=frame.shape[:2]
    x,y,a,b=box*[w,h,w,h]
    side=max(a,b)*1.12
    origin=np.array([x+a/2,y+b/2])-side/2
    spec=net.get_inputs()[0]
    n=192
    m=np.column_stack((np.eye(2),-origin))*n/side
    crop=cv2.warpAffine(frame,m,(n,n))[:,:,::-1]
    dtype={'tensor(int32)':np.int32,'tensor(uint8)':np.uint8}[spec.type]
    points=net.run(None,{spec.name:np.ascontiguousarray(crop[None],dtype=dtype)})[0].reshape(17,3)
    result={}
    for i,(py,px,c) in enumerate(points):
        p=(origin+side*np.array([px,py]))/[w,h]
        if c>=.42 and np.all((p>=0)&(p<=1)):result[i]=p
    return result


def gap(p,b):
    return np.linalg.norm(np.maximum(0,np.maximum(b[:2]-p,p-b[:2]-b[2:])))


from skeleton261 import angles as posture


class Events:
    def __init__(self,emit):
        self.emit=emit
        self.reset()

    def reset(self):
        self.last={}
        self.pairs={}
        self.prev=None
        self.boxes=[]
        self.time=None

    def update(self,t,gray,tracks,faces,poses):
        if self.time is not None and t-self.time>1250:self.reset()
        m=camera(self.prev,gray,self.boxes)
        if m is not None:
            h,w=gray.shape
            d=-residual(m,gray.shape,np.array([.5,.5]),np.array([.5,.5]))
            roll=math.degrees(math.atan2(m[1,0],m[0,0]))
            zoom=math.hypot(*m[0,:2])
            if np.linalg.norm(d)>.055 or abs(roll)>4 or abs(zoom-1)>.08:
                self.emit(self.time,'action',f'{self.time}-{t} background shift={d[0]*100:+.0f},{d[1]*100:+.0f}% roll={roll:+.0f}deg scale={zoom:.2f}')
        self.prev,self.boxes,self.time=gray,[b for _,b in tracks.values()],t
        assigned={}
        for p,mouth,angle in faces:
            options=[(np.linalg.norm((p-b[:2])/b[2:] - [.5,.25]),i)
                     for i,(name,b) in tracks.items() if name=='person' and i not in assigned and gap(p,b)<.025]
            if options:assigned[min(options)[1]]=(p,mouth,angle)
        current={}
        active=set()
        for i,(name,b) in tracks.items():
            center=b[:2]+b[2:]/2
            pose=poses.get(i,{})
            f=assigned.get(i)
            head=f[0] if f else pose.get(0)
            old=self.last.get(i)
            tag=f'O{i}({name})'
            current[i]=(t,center,f,pose,head)
            if old:
                s,c,face,joints,prior=old
                changes=[]
                if m is not None:
                    dx,dy=residual(m,gray.shape,c,center)
                    if math.hypot(dx,dy)>.07:changes.append(f'box vs background {dx*100:+.0f},{dy*100:+.0f}%')
                if f and face and abs(f[2]-face[2])>15:
                    changes.append(f'eye-line roll {face[2]:.0f}->{f[2]:.0f}deg')
                if head is not None and prior is not None and bool(f)==bool(face):
                    delta=(head-center)-(prior-c)
                    if abs(delta[1])>.065:changes.append(f'head vs box dy={delta[1]*100:+.0f}%')
                if pose and joints:
                    before=posture(joints,gray.shape)
                    for label,value in posture(pose,gray.shape).items():
                        if label in before and abs(value-before[label])>25:
                            joint={'joint7':'left elbow','joint8':'right elbow','joint13':'left knee','joint14':'right knee'}.get(label,label)
                            changes.append(f'{joint} {before[label]:.0f}->{value:.0f}deg')
                for j in (9,10):
                    if j in pose and j in joints:
                        dy=(pose[j]-center-joints[j]+c)[1]
                        if abs(dy)>.09:changes.append(f'wrist{j} vs box dy={dy*100:+.0f}%')
                if changes:self.emit(s,'action',f'{s}-{t} {tag} '+', '.join(changes))
            if name!='person':continue
            anchors={f'wrist{j}':pose[j] for j in (9,10) if j in pose}
            if f:anchors['mouth']=f[1]
            if head is not None:anchors['head']=head
            if f and old is None:
                self.emit(t,'action',f'{t} {tag} face@{head[0]*100:.0f},{head[1]*100:.0f} eye-line roll={f[2]:.0f}deg')
            for k,(other,box) in tracks.items():
                if i==k:continue
                for part,p in anchors.items():
                    if other=='person' and not any(j in poses.get(k,{}) for j in (5,6)):continue
                    if part=='head' and other!='person' or part=='mouth' and other=='person':continue
                    target=box
                    label=f'O{k}({other})'
                    if other=='person' and any(j in poses.get(k,{}) for j in (5,6)):
                        dist=min(np.linalg.norm(p-poses[k][j]) for j in (5,6) if j in poses[k])
                        label+='.shoulder'
                    else:dist=gap(p,target)
                    key=(tag,part,label)
                    active.add(key)
                    q=self.pairs.setdefault(key,deque(maxlen=6))
                    q.append((t,dist))
                    if len(q)<3:continue
                    before,near,after=q[0],q[-2],q[-1]
                    if before[1]>.09 and near[1]<.045:
                        state='stays near' if after[1]<.055 else 'moves away'
                        self.emit(before[0],'action',f'{before[0]}-{t} {tag}.{part} to {label} gap% {before[1]*100:.0f}->{near[1]*100:.0f}@{near[0]}->{after[1]*100:.0f} ({state})')
                        q.clear()
        self.pairs={k:q for k,q in self.pairs.items() if k in active}
        self.last=current
        return assigned.keys()


class Views:
    """Link recurring compositions across edits without assigning identities."""
    def __init__(self,emit):
        self.emit=emit
        self.recent=deque(maxlen=24)
        self.orb=cv2.ORB_create(300,edgeThreshold=12,fastThreshold=10)
        self.matcher=cv2.BFMatcher(cv2.NORM_HAMMING)

    def add(self,t,gray):
        if min(gray.shape)<48:return
        keys,desc=self.orb.detectAndCompute(gray,None)
        if desc is None or len(desc)<20:return
        xy=np.float32([k.pt for k in keys])
        best=13
        for s,old,d in self.recent:
            if t-s<1400:continue
            matches=[a for a,b in self.matcher.knnMatch(d,desc,k=2)
                     if a.distance<.73*b.distance and a.distance<55]
            if len(matches)<=best:continue
            p=old[[a.queryIdx for a in matches]]
            q=xy[[a.trainIdx for a in matches]]
            m,v=cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=3)
            if m is None or v.sum()<=best or v.mean()<.60:continue
            if np.any(np.ptp(q[v.ravel()>0],axis=0)<np.array(gray.shape[::-1])*.29):continue
            best=int(v.sum())
            earlier=s
        if best>13:self.emit(t,'context',f'{t}ms similar view to {earlier}ms ({best} aligned features, identity unknown)')
        self.recent.append((t,xy,desc))
