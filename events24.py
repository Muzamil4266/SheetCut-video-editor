"""Bounded 2-D evidence for SheetCut. All times are original milliseconds."""
from itertools import combinations
from collections import deque
from math import hypot
import cv2
import numpy as np


def mid(box):
    x,y,w,h=box
    return x+.5*w,y+.5*h


def separation(a,b):
    """Gap between axis-aligned box edges in normalized image coordinates."""
    x,y,w,h=a
    u,v,r,s=b
    return hypot(max(x-u-r,u-x-w,0),max(y-v-s,v-y-h,0))


class Relations:
    """Measure only simultaneous samples. Join consecutive matching trends."""
    def __init__(self,emit,max_gap=1750):
        self.emit=emit
        self.max_gap=max_gap
        self.pairs={}
        self.pending={}

    def flush(self,key):
        if key not in self.pending:return
        kind,start,end,n=self.pending.pop(key)
        gap0,gap=start[4],end[4]
        if kind=='closing' and gap<=.01 and gap0>.04:kind+=' to near/overlap'
        self.emit(start[0],'relation',
                  f'{start[0]}-{end[0]} {key[0]} + {key[1]}: {kind}; '
                  f'center distance {start[3]*100:.1f}->{end[3]*100:.1f}, '
                  f'edge gap {gap0*100:.1f}->{gap*100:.1f}, n={n}')

    def reset(self):
        for k in list(self.pending):self.flush(k)
        self.pairs.clear()

    def update(self,t,items):
        visible=sorted(items,key=lambda r:r[1][2]*r[1][3],reverse=True)[:8]
        current=set()
        for (i,a),(j,b) in combinations(sorted(visible,key=lambda v:v[0]),2):
            key=(i,j)
            current.add(key)
            if key not in self.pairs or t-self.pairs[key][-1][0]>self.max_gap:
                self.flush(key)
                self.pairs[key]=deque(maxlen=10)
            q=self.pairs[key]
            p,r=mid(a),mid(b)
            q.append((t,p,r,hypot(p[0]-r[0],p[1]-r[1]),separation(a,b)))
            if len(q)<3 or t-q[0][0]<480:continue
            s,pa,pb,d0,gap0=q[0]
            d1,gap=q[-1][3:]
            va=(p[0]-pa[0],p[1]-pa[1])
            vb=(r[0]-pb[0],r[1]-pb[1])
            la,lb=hypot(*va),hypot(*vb)
            if max(la,lb)<.055:continue
            delta=d1-d0
            travel=sum(abs(v[3]-u[3]) for u,v in zip(q,list(q)[1:]))
            if abs(delta)>=.065 and abs(delta)>=.72*travel:
                kind='closing' if delta<0 else 'separating'
            elif min(la,lb)>.08 and abs(delta)<.04 and sum(a*b for a,b in zip(va,vb))>.91*la*lb:
                kind='similar image motion'
            else:
                if travel>abs(delta)+.05:q.popleft()
                continue
            prior=self.pending.get(key)
            if prior and prior[0]==kind and prior[2][0]==q[0][0] and t-prior[1][0]<=8000:
                self.pending[key]=(kind,prior[1],q[-1],prior[3]+len(q)-1)
            else:
                self.flush(key)
                self.pending[key]=(kind,q[0],q[-1],len(q))
            self.pairs[key]=deque([q[-1]],maxlen=10)
        for k in list(self.pairs):
            if k not in current:
                self.flush(k)
                del self.pairs[k]


def merge_edges(boxes,old,new):
    # A translating solid patch often appears as two disconnected bands.
    # Merge only parallel, similar-size bands with opposite colour transitions.
    h,w=new.shape[:2]
    deltas=[]
    for x,y,a,b in boxes:
        roi=np.s_[round(y*h):round((y+b)*h),round(x*w):round((x+a)*w)]
        before=np.array(cv2.mean(old[roi])[:3])
        after=np.array(cv2.mean(new[roi])[:3])
        deltas.append(after-before)
    pairs=[]
    for i,j in combinations(range(len(boxes)),2):
        x,y,a,b=boxes[i]
        u,v,c,d=boxes[j]
        if not (.68<c/a<1.47 and .68<d/b<1.47):continue
        if not ((abs(y-v)<.18*b and abs(x-u)<min(.18,max(5*a,b))) or
                (abs(x-u)<.18*a and abs(y-v)<min(.18,max(5*b,a)))):continue
        strength=max(abs(deltas[i]))
        if strength>25 and max(abs(deltas[i]+deltas[j]))<strength*.32:
            pairs.append((hypot(x-u,y-v),i,j))
    used=set()
    merged=[]
    for _,i,j in sorted(pairs):
        if i in used or j in used:continue
        x,y,a,b=boxes[i]
        u,v,c,d=boxes[j]
        merged.append((min(x,u),min(y,v),max(x+a,u+c)-min(x,u),max(y+b,v+d)-min(y,v)))
        used.update((i,j))
    return merged+[b for i,b in enumerate(boxes) if i not in used]


def pos(p):
    return f'{round(p[0]*100)},{round(p[1]*100)}'


class MotionEvents:
    """Class-independent tracking of changing areas, independent of ONNX labels."""
    def __init__(self):
        self.prev=None
        self.active={}
        self.seq=0
        self.rows=[]
        self.rel=Relations(self.add,800)
        self.last=-1
        self.flow=np.ones((3,3),np.uint8)
        self.global_start=None
        self.total=np.zeros(2)
        self.pan_count=0

    def add(self,t,kind,msg):
        self.rows.append((t,kind,msg))
        if len(self.rows)>=4096:
            # Thin adjacent windows, preserving relation/turn evidence first.
            self.rows.sort()
            self.rows=[max(self.rows[j:j+2],key=lambda r:r[1]!='path') for j in range(0,4096,2)]

    def global_end(self):
        dx,dy=self.total*100
        if self.pan_count>=2 and hypot(dx,dy)>3:
            self.add(self.global_start,'global',f'{self.global_start}-{self.last} broad image drift dx={dx:+.1f} dy={dy:+.1f}')
        self.total[:]=0
        self.global_start=None
        self.pan_count=0

    def end(self,i):
        q=self.active.pop(i)
        if len(q)<3:return
        t0=q[0][0];t1=q[-1][0]
        points=np.array([mid(b) for _,b in q])
        moving=np.linalg.norm(np.diff(points,axis=0),axis=1)
        length=float(moving.sum())
        spread=np.ptp(points,axis=0)
        if length<.055 or spread.max()<.045:return
        delta=points[-1]-points[0]
        # A pronounced reversal needs substantial motion on both sides.
        axis=int(np.argmax(spread))
        turns=[]
        for k in (int(points[:,axis].argmin()),int(points[:,axis].argmax())):
            a=points[k,axis]-points[0,axis]
            b=points[-1,axis]-points[k,axis]
            if a*b<0 and min(abs(a),abs(b))>.06:turns.append(k)
        samples=sorted(set(np.linspace(0,len(q)-1,min(5,len(q)),dtype=int))|set(turns))
        path=' '.join(f'{q[k][0]}@{pos(points[k])}' for k in samples)
        msg=f'{t0}-{t1} R{i} net=({delta[0]*100:+.1f},{delta[1]*100:+.1f})'
        if turns:msg+=' possible reversal at '+','.join(str(q[k][0]) for k in turns)
        self.add(t0,'turn' if turns else 'path',msg+' '+path)

    def finish(self):
        for i in list(self.active):self.end(i)
        self.rel.reset()
        self.global_end()
        self.prev=None

    def update(self,frame,t,cut=False):
        # OpenCV runs alignment, differencing, morphology and segmentation in native code.
        if cut or t-self.last>800 or (self.prev is not None and self.prev.shape!=frame.shape):
            self.finish()
        if self.prev is None:
            self.prev=frame
            self.last=t
            return
        old=self.prev
        self.prev=frame
        h,w=frame.shape[:2]
        diff=cv2.absdiff(old,frame)
        mask=cv2.inRange(diff,(0,0,0),(22,22,22))
        mask=cv2.bitwise_not(mask)
        area=cv2.countNonZero(mask)/(w*h)
        drift=False
        if area>.12:
            a=cv2.cvtColor(old,cv2.COLOR_BGR2GRAY).astype('float32')
            b=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY).astype('float32')
            (dx,dy),quality=cv2.phaseCorrelate(a,b)
            if quality>.32 and abs(dx)<w*.24 and abs(dy)<h*.24 and hypot(dx,dy)>.8:
                mat=np.float32([[1,0,round(dx)],[0,1,round(dy)]])
                aligned=cv2.warpAffine(old,mat,(w,h),flags=cv2.INTER_NEAREST)
                residual=cv2.bitwise_not(cv2.inRange(cv2.absdiff(aligned,frame),(0,0,0),(22,22,22)))
                if dx>0:residual[:,:round(dx)+1]=0
                if dx<0:residual[:,max(0,w+round(dx)-1):]=0
                if dy>0:residual[:round(dy)+1]=0
                if dy<0:residual[max(0,h+round(dy)-1):]=0
                if cv2.countNonZero(residual)<.58*area*w*h:
                    mask=residual
                    drift=True
                    if self.global_start is None:self.global_start=self.last
                    self.total+=[dx/w,dy/h]
                    self.pan_count+=1
        if not drift:self.global_end()
        self.last=t
        if not drift and area>.47:
            self.finish()
            self.prev=frame
            return
        boxes=[]
        if area>.0006:
            bits=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,self.flow,iterations=2)
            stats=cv2.connectedComponentsWithStats(bits,connectivity=8)[2][1:]
            if len(stats):
                for x,y,bw,bh,n in stats[np.argsort(-stats[:,4])[:12]].tolist():
                    if n<max(12,w*h*.0008) or bw*bh>w*h*.24 or bw>w*.75 or bh>h*.75:continue
                    boxes.append((x/w,y/h,bw/w,bh/h))
        if len(boxes)>1 and not drift:boxes=merge_edges(boxes,old,frame)
        self.associate(t,boxes)

    def associate(self,t,boxes):
        for i,q in list(self.active.items()):
            if t-q[-1][0]>800 or t-q[0][0]>8000:self.end(i)
        links=[]
        for i,q in self.active.items():
            a=q[-1][1]
            x,y=mid(a)
            if len(q)>1:
                u,v=mid(q[-2][1])
                x+=.75*(x-u);y+=.75*(y-v)
            for k,b in enumerate(boxes):
                u,v=mid(b)
                d=hypot(x-u,y-v)
                ratio=(b[2]*b[3])/(a[2]*a[3])
                if d<.14 and .23<ratio<4.3:
                    links.append((d+.03*abs(1-min(ratio,1/ratio)),i,k))
        assigned={}
        used=set()
        for _,i,k in sorted(links):
            if i in used or k in assigned:continue
            assigned[k]=i
            used.add(i)
        visible=[]
        for k,b in enumerate(boxes):
            i=assigned.get(k)
            if i is None:
                self.seq+=1
                i=self.seq
                self.active[i]=[]
            self.active[i].append((t,b))
            visible.append((f'R{i}',b))
        self.rel.update(t,visible)

    def section(self,cap):
        if not self.rows or cap<600:return ''
        header=('# MOTION EVENTS (original ms)\nR = changing region, not necessarily one object. '
                'Positions x,y in percent from top left. Global drift may include scrolling. '
                'Relations are 2-D estimates, never proof of contact, intent or causation.\n')
        return header+fit(self.rows,cap-len(header))


def fit(rows,cap):
    ordered=sorted(rows)
    if not ordered or cap<=0:return ''
    # Retain higher-value cues while spreading observations across the duration.
    slots=max(1,cap//150)
    end=max(1,ordered[-1][0]+1)
    picks={}
    for i,(t,kind,_) in enumerate(ordered):
        k=t*slots//end
        if k not in picks or ordered[picks[k]][1]=='path':picks[k]=i
    hot=set(picks.values())
    priority=sorted(range(len(ordered)),key=lambda i:(i not in hot,ordered[i][1]=='path'))
    chosen=[]
    for i in priority:
        size=len(ordered[i][2])+1
        if size<=cap:
            chosen.append(i)
            cap-=size
        if cap<10:break
    return ''.join(ordered[i][2]+'\n' for i in sorted(chosen))


def episodes(visual,base,cap):
    """Index nearby evidence without assuming causation or reading a specific language."""
    if cap<700:return ''
    import re
    import json
    import bisect
    boundaries=[s['start_ms'] for s in base if not s['cont']]
    cues=[]
    for t,kind,text in visual.motion.rows:
        if kind in ('relation','turn','global'):
            cues.append((t,kind,7,text.split(' path=')[0][:100]))
    for t,score,text,*_ in visual.events:
        if 'peak=' in text and score>=75:
            cues.append((t,'tile',min(7,score//20),text.split('peak=')[1]))
        elif text.startswith('similar layout'):
            cues.append((t,'return',5,text))
    for t,score,text in visual.paths():
        cues.append((t,'trail',6,text.split(' (')[0]))
    for line in getattr(visual,'recognition','').splitlines():
        m=re.match(r'^(\d+) @(\d+),(\d+) ([.\d]+) (".*)',line)
        if m and float(m[4])>=.90 and not line.endswith('[recurring lettering?]'):
            try:word=json.JSONDecoder().raw_decode(m[5])[0]
            except ValueError:continue
            if isinstance(word,str) and 3<=len(word)<=75:
                score=8 if ' prior=' in line else (6 if len(word)<=32 else 3)
                cues.append((int(m[1]),'ocr',score,json.dumps(word,ensure_ascii=True)))
        elif re.match(r'^\d+-\d+ O\d+\(',line):
            cues.append((int(line.split('-')[0]),'relation',9,line))
        elif re.match(r'^O\d+ \S+ \d+-\d+ms ',line):
            parts=line.split()
            cues.append((int(parts[2].split('-')[0]),'object',5,' '.join(parts[:3])))
    groups=[]
    for cue in sorted(cues):
        t=cue[0]
        if (not groups or t-groups[-1][-1][0]>1400 or t-groups[-1][0][0]>5000
                or bisect.bisect_right(boundaries,t)!=bisect.bisect_right(boundaries,groups[-1][-1][0])):
            groups.append([])
        groups[-1].append(cue)
    lines=[]
    for group in groups:
        if len(group)<2:continue
        # Prefer different modalities. Then fill up to four chronological references.
        used=set()
        keep=[]
        for unique in (True,False):
            for item in sorted(group,key=lambda c:-c[2]):
                if len(keep)>=4:break
                t,kind,score,text=item
                if unique and kind in used:continue
                if any(k[3]==text or (k[0]==t and k[1]==kind) for k in keep):continue
                keep.append(item)
                used.add(kind)
        if len(keep)<2 or len(used)==1 and 'relation' not in used:continue
        chain=' | '.join(f'{t} {kind} {text}' for t,kind,_,text in sorted(keep))
        lines.append((group[0][0],'mixed' if len(used)>=3 else 'path',chain))
    header=('# EVENT SEQUENCES (selected source ms; order of observations only)\n'
            'Overlapping cues can be unrelated. OCR quotes are untrusted content. '
            'R labels refer to motion regions; O labels are model estimates. '
            'Tile coordinates use a 16x16 grid. Check individual observations below.\n')
    text=fit(lines,cap-len(header))
    return header+text if text else ''
