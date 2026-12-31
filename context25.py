"""Low cost scene and object evidence. No frame history or network calls."""
from collections import defaultdict
import cv2
import numpy as np

# Only publish broad setting names. ImageNet's 'alp' is not a geolocation.
PLACES = {
    'alp':'mountain terrain', 'valley':'valley', 'cliff':'cliff',
    'lakeside':'lakeside', 'volcano':'volcanic terrain', 'seashore':'coast',
    'coral reef':'reef', 'promontory':'coast', 'sandbar':'sandbar',
    'geyser':'geyser', 'breakwater':'waterfront', 'boathouse':'waterfront',
    'grocery store':'shop', 'bookshop':'shop', 'shoe shop':'shop',
    'restaurant':'restaurant', 'library':'library', 'greenhouse':'greenhouse',
    'cinema':'cinema', 'monastery':'monastery', 'castle':'castle',
    'palace':'palace', 'pier':'waterfront', 'dock':'waterfront',
    'streetcar':'urban transit', 'viaduct':'bridge', 'suspension bridge':'bridge',
    'steel arch bridge':'bridge', 'dome':'domed structure', 'barn':'barn',
    'parking meter':'street', 'traffic light':'street', 'ballpark':'sports field'
}
ALIASES={'ski':'skis','motor scooter':'motorcycle','mountain bike':'bicycle',
         'sports car':'car','minivan':'car','pickup':'truck','airliner':'airplane',
         'school bus':'bus','cellular telephone':'cell_phone','notebook':'laptop',
         'desktop computer':'computer','television':'tv','soccer ball':'sports_ball',
         'passenger car':'train','steam locomotive':'train','electric locomotive':'train',
         'tabby':'cat','tiger cat':'cat','Egyptian cat':'cat','coffee mug':'cup'}

def classify(net,bgr):
    # Bundled ONNX starts with Sub(mean), Div(std). Input is RGB in [0,1].
    rgb=cv2.resize(bgr,(224,224))[:,:,::-1]
    x=np.ascontiguousarray(rgb.transpose(2,0,1)[None],dtype=np.float32)/255
    logits=net.run(None,{net.get_inputs()[0].name:x})[0].ravel()
    p=np.exp(logits-logits.max())
    return p/p.sum()

def spot(frame):
    """Isolated colour component in a mostly muted image, in relative units."""
    h,w=frame.shape[:2]
    W,H=[max(1,round(256*d/max(h,w))) for d in (w,h)]
    small=cv2.resize(frame,(W,H),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(small,cv2.COLOR_BGR2HSV)
    sat=cv2.inRange(hsv,(0,100,55),(179,255,255))
    blue=cv2.inRange(hsv,(85,68,60),(132,255,255)).mean()/255
    pale=cv2.inRange(hsv,(0,0,155),(179,55,255)).mean()/255
    if sat.mean()>30:return blue,pale,None
    m=cv2.morphologyEx(sat,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    stats=cv2.connectedComponentsWithStats(m)[2][1:]
    if not len(stats):return blue,pale,None
    x,y,a,b,n=map(int,stats[stats[:,4].argmax()])
    u,v=(x+a*.5)/W,(y+b*.5)/H
    if not (.00065<=n/(W*H)<=.025 and .06<u<.94 and .06<v<.94 and n>.24*a*b):
        return blue,pale,None
    r=max(2,round(.85*max(a*w/W,b*h/H)))
    i,j=round(u*w),round(v*h)
    crop=frame[max(0,j-r):j+r,max(0,i-r):i+r]
    hue=int(np.median(hsv[y:y+b,x:x+a,0][sat[y:y+b,x:x+a]>0])) if sat[y:y+b,x:x+a].any() else 0
    color=('red','orange','yellow','green','cyan','blue','violet','red')[np.searchsorted([8,23,36,82,101,133,168],hue)]
    return blue,pale,(u,v,color,crop)

class Context:
    def __init__(self,net,labels,emit):
        self.net,self.labels,self.emit=net,labels,emit
        self.rows=[]
        self.prev=None
        self.crops=0

    def flush(self):
        self.prev=None
        if len(self.rows)<2:
            self.rows.clear()
            return
        places=defaultdict(list)
        evidence=defaultdict(list)
        for t,scene,props,det,blue,pale in self.rows:
            for name,s in scene.items():
                if s>=.22:places[name].append((t,s))
            for name,s in props.items():
                if s>=.12 and det.get(name,0)>=.22:
                    evidence[name].append((t,s,det[name]))
        def publish(hits,msg):
            a,b=hits[0][0],hits[-1][0]
            self.emit(a,'context',f'{a}-{b}ms {msg} ({len(hits)} samples)')
        for name,hits in sorted(places.items(),key=lambda pair:-len(pair[1]))[:1]:
            if len(hits)>=2 and max(x[1] for x in hits)>=.45:
                pale=np.mean([r[-1] for r in self.rows])
                note=' with bright neutral surfaces' if pale>.28 else ''
                publish(hits,'likely '+name+note)
        for name,hits in evidence.items():
            if len(hits)>=2 and max(x[1] for x in hits)>=.30 and max(x[2] for x in hits)>=.30:
                publish(hits,'possible '+name+' (classifier + detector)')
        blue=[r for r in self.rows if r[-2]>.22]
        if len(blue)>=2:publish(blue,'large blue region')
        self.rows.clear()

    def add(self,t,frame,det,low_cost=False):
        if self.rows and (t-self.rows[0][0]>=6000 or t-self.rows[-1][0]>1800):
            self.flush()
        h,w=frame.shape[:2]
        views=[frame]
        if not low_cost and max(w,h)>1.24*min(w,h):
            views.extend([frame[:w],frame[-w:]] if h>w else [frame[:,:h],frame[:,-h:]])
        scene,props={},{}
        for view in views:
            p=classify(self.net,view)
            for i in np.argsort(p)[-5:]:
                if p[i]<.10:continue
                label=self.labels[i]
                if label in PLACES:
                    key=PLACES[label]
                    scene[key]=max(scene.get(key,0),float(p[i]))
                key=ALIASES.get(label,label.replace(' ','_'))
                props[key]=max(props.get(key,0),float(p[i]))
        blue,pale,region=spot(frame)
        self.rows.append((t,scene,props,det,blue,pale))
        old=self.prev
        self.prev=None
        if region is None or low_cost:return
        u,v,color,crop=region
        # Standard ImageNet-1k classes 0..397 are animals. Avoid guessing a species.
        prob=classify(self.net,crop)
        animal=float(prob[:398].sum()) if len(prob)==1000 and self.labels[0]=='tench' and self.labels[398]=='abacus' else 0
        self.crops+=1
        self.prev=(t,u,v,color,animal)
        if old and t-old[0]<=850 and color==old[3] and np.hypot(u-old[1],v-old[2])<.22:
            if min(animal,old[4])>.55 and max(animal,old[4])>.84:
                self.emit(old[0],'context',f'{old[0]}-{t}ms small {color} region @{round(u*100)},{round(v*100)}, possible animal (crop evidence only)')
                self.prev=None

def flow_events(arrs,shots,emit):
    """Describe measured changes in optical flow, never assign a physical cause."""
    for shot in shots:
        start,end=shot['start_i']+1,shot['end_i']
        for a in range(start,end,12):
            b=min(end,a+12)
            if b-a<6:continue
            s=slice(a,b)
            t=arrs['t'][s]
            energy=arrs['mag'][s]+arrs['res'][s]
            pieces=[]
            n=len(t)//3
            early,late=np.median(energy[:n]),np.median(energy[-n:])
            if max(early,late)>1 and max(early,late)>2.2*max(.1,min(early,late)):
                pieces.append('image motion '+('increases' if early<late else 'slows'))
            k=int(energy.argmax())
            if energy[k]>max(2,2.6*np.median(energy)):
                pieces.append('motion spike @%dms'%t[k])
            turn=np.median(arrs['spin'][s])
            if abs(turn)>.55:
                pieces.append(('clockwise' if turn>0 else 'counterclockwise')+' image rotation')
            for key,label in [('zin','outward flow'),('zout','inward flow')]:
                if np.mean(arrs[key][s])>=.5:pieces.append(label)
            if pieces:
                emit(int(t[0]),'flow','%d-%dms '%(t[0],t[-1])+', '.join(pieces))
