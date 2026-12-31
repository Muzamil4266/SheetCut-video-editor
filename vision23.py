"""Local recognition worker. No downloads or cloud inference."""
import sys, time, json, math, re
from pathlib import Path
from collections import OrderedDict
import numpy as np
import cv2
import onnxruntime as ort
ort.disable_telemetry_events()

ROOT=Path(__file__).resolve().parent
LABELS="""person bicycle car motorcycle airplane bus train truck boat traffic_light fire_hydrant stop_sign parking_meter bench bird cat dog horse sheep cow elephant bear zebra giraffe backpack umbrella handbag tie suitcase frisbee skis snowboard sports_ball kite baseball_bat baseball_glove skateboard surfboard tennis_racket bottle wine_glass cup fork knife spoon bowl banana apple sandwich orange broccoli carrot hot_dog pizza donut cake chair couch potted_plant bed dining_table toilet tv laptop mouse remote keyboard cell_phone microwave oven toaster sink refrigerator book clock vase scissors teddy_bear hair_drier toothbrush""".split()


def model(name):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    opts.log_severity_level=3
    opts.add_session_config_entry("session.intra_op.allow_spinning","0")
    return ort.InferenceSession(str(ROOT/name),opts,providers=['CPUExecutionProvider'])


def run(net,img):
    x=np.ascontiguousarray(img.transpose(2,0,1)[None],dtype=np.float32)
    return net.run(None,{net.get_inputs()[0].name:x})


class Reader:
    def __init__(self):
        self.det=model('pp-ocrv6_tiny_det.onnx')
        self.rec=model('models23/rec.onnx')
        self.chars=['']+self.rec.get_modelmeta().custom_metadata_map['character'].splitlines()+[' ']
        self.cache=OrderedDict()
        self.calls=self.hits=0

    def line(self,im):
        # Cache only identical resized crops. Never approximate changing digits.
        h,w=im.shape[:2]
        width=min(640,max(32,round(48*w/h)))
        small=cv2.resize(im,(width,48))
        import hashlib
        key=hashlib.blake2s(small,digest_size=16).digest()
        if key in self.cache:
            self.hits+=1
            self.cache.move_to_end(key)
            return self.cache[key]
        self.calls+=1
        canvas=np.zeros((48,((width+31)//32)*32,3),np.float32)
        canvas[:,:width]=small.astype(np.float32)/127.5-1
        pred=run(self.rec,canvas)[0][0]
        ids=pred.argmax(1)
        keep=(ids!=0)&(ids!=np.r_[-1,ids[:-1]])
        s=''.join(self.chars[i] for i in ids[keep]).strip()
        conf=float(pred.max(1)[keep].mean()) if keep.any() else 0
        self.cache[key]=(s,conf)
        if len(self.cache)>768:self.cache.popitem(last=False)
        return s,conf

    def read(self,frame,stop,limit=10):
        h,w=frame.shape[:2]
        scale=640/max(h,w)
        H,W=[max(32,round(d*scale/32)*32) for d in (h,w)]
        im=cv2.resize(frame,(W,H))[:,:,::-1].astype(np.float32)/255
        m=run(self.det,(im-[.485,.456,.406])/[.229,.224,.225])[0][0,0]
        mask=np.uint8(m>.30)
        contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        boxes=[]
        for c in contours:
            x,y,a,b=cv2.boundingRect(c)
            if a<8 or b<3 or a<b or b>H*.34 or y+b<H*.035:continue
            if m[y:y+b,x:x+a].max()<.58:continue
            pad=max(2,round(.55*b))
            x1=max(0,int((x-pad)*w/W));x2=min(w,math.ceil((x+a+pad)*w/W))
            y1=max(0,int((y-pad)*h/H));y2=min(h,math.ceil((y+b+pad)*h/H))
            boxes.append((b*math.sqrt(a),x1,y1,x2,y2))
        results=[]
        ranked=sorted(boxes,reverse=True)
        # Give short, centred confirmations a chance alongside long lines.
        nearby=[row for row in ranked[limit:] if abs(row[1]+row[3]-w)<.24*w
                and row[2]>.55*h and row[3]-row[1]<.65*w]
        for _,x,y,r,b in ranked[:limit]+nearby[:2]:
            if time.monotonic()>=stop:break
            text,conf=self.line(frame[y:b,x:r])
            if conf>=.80 and len(text)>=2 and any(c.isalnum() for c in text):
                results.append((round((x+r)*50/w),round((y+b)*50/h),text[:100],round(conf,2)))
        return sorted(results,key=lambda v:(v[1],v[0]))


class Detector:
    def __init__(self):
        self.net=model('models23/nano.onnx')

    def detect(self,im):
        h,w=im.shape[:2]
        k=416/max(w,h)
        W,H=max(1,round(w*k)),max(1,round(h*k))
        x,y=(416-W)//2,(416-H)//2
        img=np.zeros((416,416,3),np.float32)
        img[y:y+H,x:x+W]=cv2.resize(im,(W,H))
        outs=run(self.net,(img-[103.53,116.28,123.675])/[57.375,57.12,58.395])
        maxima=np.maximum.reduce([a[0].max(axis=0) for a in outs[:3]])
        self.support={LABELS[i]:float(maxima[i]) for i in np.flatnonzero(maxima>=.22)}
        boxes=[];scores=[];classes=[]
        for cls,raw in zip(outs[:3],outs[3:]):
            cls=cls[0]
            prob=cls.max(1)
            ix=np.flatnonzero(prob>=.44)
            if not ix.size:continue
            side=math.isqrt(len(cls))
            stride=416//side
            z=raw[0,ix].reshape(-1,4,8)
            z=np.exp(z-z.max(2,keepdims=True))
            dist=(z@np.arange(8))/z.sum(2)*stride
            for j,(l,t,r,b) in zip(ix,dist):
                cx=(j%side+.5)*stride-.5-x
                cy=(j//side+.5)*stride-.5-y
                left,top=max(0,(cx-l)/W),max(0,(cy-t)/H)
                bw,bh=min(1,(cx+r)/W)-left,min(1,(cy+b)/H)-top
                if bw<.01 or bh<.01:continue
                boxes.append([float(left),float(top),float(bw),float(bh)])
                scores.append(float(prob[j])); classes.append(int(cls[j].argmax()))
        if not boxes:return []
        # Offset classes so overlapping different objects survive suppression.
        nms=[[a+2*c,b,w,h] for (a,b,w,h),c in zip(boxes,classes)]
        keep=np.asarray(cv2.dnn.NMSBoxes(nms,scores,.43,.5)).ravel()
        return [(LABELS[classes[i]],scores[i],np.array(boxes[i])) for i in keep[:20]]


def center(box):
    return box[:2]+box[2:]*.5


def overlap(a,b):
    size=np.maximum(0,np.minimum(a[:2]+a[2:],b[:2]+b[2:])-np.maximum(a[:2],b[:2]))
    inter=size[0]*size[1]
    return inter/(a[2]*a[3]+b[2]*b[3]-inter+1e-8)


def point(box):
    return ','.join(str(round(100*x)) for x in center(box))


from events24 import Relations

class Tracker:
    """Short-lived class + geometry associations, with native LK between detections."""
    def __init__(self,emit):
        self.links=Relations(emit)
        self.active={}
        self.seq=0
        self.emit=emit
        self.prev=None

    def step(self,gray):
        if self.prev is not None and self.active:
            h,w=gray.shape
            points=[]
            for tr in self.active.values():
                x,y,a,b=tr['box']*[w,h,w,h]
                points.extend([(x+i*a,y+j*b) for i in (.2,.5,.8) for j in (.2,.5,.8)])
            p=np.array(points,np.float32)
            q,status,err=cv2.calcOpticalFlowPyrLK(self.prev,gray,p,None,winSize=(17,17),maxLevel=2)
            valid=(status.ravel()>0)&(err.ravel()<24)
            for i,tr in enumerate(self.active.values()):
                sl=slice(i*9,(i+1)*9)
                movement=(q-p)[sl][valid[sl]]
                if len(movement)>=4:
                    offset=np.median(movement,axis=0)/[w,h]
                    box=tr['box']
                    box[:2]=np.clip(box[:2]+offset,0,1-box[2:])
        self.prev=gray

    def finish(self,i):
        tr=self.active.pop(i)
        hits=tr['hits']
        if len(hits)<2:return
        if tr['label']!='person' and len(hits)<4 and tr['best']<.72:return
        t0,a=hits[0];t1,b=hits[-1]
        dx,dy=center(b)-center(a)
        v=math.hypot(dx,dy)*100000/max(1,t1-t0)
        path=' '.join('%d@%s'%(hits[j][0],point(hits[j][1])) for j in
                      np.linspace(0,len(hits)-1,min(len(hits),6),dtype=int))
        if tr['label']=='person':
            path+=f" face_matches={tr.get('face_hits',0)}/{len(hits)}"
        if tr['label']!='person' and tr['best']<.72:
            path+=' uncertain-label'
        ratio=np.sqrt(np.prod(b[2:])/max(1e-7,np.prod(a[2:])))
        if ratio>1.23 or ratio<.81:path+=f" box-scale={ratio:.2f}x"
        self.emit(t0,'object',f"O{i} {tr['label']} {t0}-{t1}ms hits={len(hits)} max={tr['best']:.2f} "
                  f"net=({dx*100:+.1f},{dy*100:+.1f}) rate={v:.1f} path={path}")

    def reset(self):
        self.links.reset()
        for i in list(self.active):self.finish(i)
        self.prev=None

    def update(self,t,dets,gray=None):
        features=[]
        for _,_,box in dets:
            if gray is None:
                features.append(None)
                continue
            h,w=gray.shape
            x,y,a,b=np.rint(box*[w,h,w,h]).astype(int)
            roi=gray[y:y+max(1,b),x:x+max(1,a)]
            hist=np.bincount(roi.ravel()//16,minlength=16)
            features.append(np.sqrt(hist/max(1,roi.size)))
        for i,tr in list(self.active.items()):
            if t-tr['hits'][-1][0]>1750 or t-tr['hits'][0][0]>30000:
                self.finish(i)
        pairs=[]
        for i,tr in self.active.items():
            a=tr['box']
            for k,(name,score,b) in enumerate(dets):
                if tr['label']!=name:continue
                dist=np.linalg.norm(center(a)-center(b))
                iou=overlap(a,b)
                if iou>.15 or (dist<.10 and np.all(np.abs(np.log((a[2:]+1e-6)/(b[2:]+1e-6)))<.72)):
                    similarity=1.
                    if features[k] is not None and tr.get('feature') is not None:
                        similarity=float(features[k]@tr['feature'])
                        if similarity<.48 and iou<.50:continue
                    pairs.append((iou-dist+.35*similarity,i,k))
        used=set(); matched=set()
        for _,i,k in sorted(pairs,reverse=True):
            if i in matched or k in used:continue
            used.add(k);matched.add(i)
            name,score,b=dets[k]
            tr=self.active[i]
            tr['feature']=features[k]
            tr['box']=b.copy()
            tr['hits'].append((t,b.copy()))
            tr['best']=max(tr['best'],score)
        for k,(name,score,b) in enumerate(dets):
            if k in used:continue
            self.seq+=1
            self.active[self.seq]=dict(label=name,feature=features[k],box=b.copy(),hits=[(t,b.copy())],best=score)


        self.links.update(t, [(f"O{i}({tr['label']})", tr['hits'][-1][1])
                              for i,tr in self.active.items() if tr['hits'][-1][0]==t and (tr['label']=='person' or tr['best']>=.72)])


class TextHistory:
    def __init__(self):
        self.seen=OrderedDict()
        self.locations={}

    def push(self,t,rows,emit):
        for x,y,txt,conf in rows:
            key=''.join(txt.lower().split())
            if not key:continue
            old=self.seen.get(key,-99999)
            self.seen[key]=t
            self.seen.move_to_end(key)
            if len(self.seen)>1200:self.seen.popitem(last=False)
            slot=(round(x/5),round(y/3))
            pattern=re.sub('[0-9]+','#',key)
            prev=self.locations.get(slot)
            self.locations[slot]=(pattern,t,txt)
            if t-old<6000:continue
            msg=f'{t} @{x},{y} {conf:.2f} '+json.dumps(txt,ensure_ascii=True)
            if prev and prev[0]==pattern and '#' in pattern and t-prev[1]<4000 and prev[2]!=txt:
                msg+=' prior='+json.dumps(prev[2],ensure_ascii=True)
            emit(t,'text',msg)


def worker(config,out):
    cv2.setNumThreads(1)
    stop=config['stop']
    cap=cv2.VideoCapture(config['video'])
    if not cap.isOpened():raise RuntimeError('OpenCV cannot decode this input')
    fps=cap.get(cv2.CAP_PROP_FPS) or config['fps']
    if not 0<fps<=480:fps=config['fps']
    reader=Reader() if config['ocr'] else None
    detector=Detector() if config['objects'] else None
    def emit(t,kind,msg):
        out.write(json.dumps([t,kind,msg])+'\n')
        out.flush()
    from context25 import Context
    from bisect import bisect_right
    cuts=config.get('cuts',[])
    shot=None
    context=Context(model('mobilenetv3_small.onnx'),(ROOT/'imagenet_classes.txt').read_text(encoding='utf8').splitlines(),emit) if detector else None
    history=TextHistory()
    from action_map33 import Outcomes
    outcomes=Outcomes(emit)
    tracker=Tracker(emit)
    from evidence26 import Events,Views,face_points,refine
    from skeleton261 import Skeleton,Sequences,Interaction,distinct
    sequences=Sequences(emit)
    contacts=Interaction(emit)
    retained=0
    events=Events(emit)
    views=Views(emit)
    face_net=pose_net=None
    pose_status='off'
    tiles=face_checks=0
    if detector:
        face_net=cv2.FaceDetectorYN.create(str(sorted(ROOT.glob('face_detection_yunet*.onnx'))[0]),'',(320,180),.72,.3,50)
        try:
            pose_net=Skeleton(model('models23/pose261.onnx'))
            pose_status='ready'
        except Exception as exc:
            pose_status='load_error'
            print('Pose initialization failed:',exc,flush=True)
    last=None
    last_ocr=last_obj=-5000
    n=frames=oc=dc=0
    t=due=0
    text_dense=False
    started=time.monotonic()
    notified=started
    end=config['duration']
    targets=set(config.get('targets',()))
    extra=0
    last_extra=-1500
    spare=True
    while time.monotonic()<stop and cap.grab():
        pts=cap.get(cv2.CAP_PROP_POS_MSEC)
        current=round(pts) if math.isfinite(pts) and pts>0 else round(n*1000/fps)
        n+=1
        pulse=n-1 in targets and spare and current-last_extra>=1000
        if current<due and not pulse:continue
        if pulse:
            extra+=1
            last_extra=current
        if current>=end:break
        ok,frame=cap.retrieve()
        if not ok:break
        t=current
        frames+=1
        now=time.monotonic()
        if now-notified>6:
            print(f'V2.7 local recognition {int(t*100/end)}% ({t//1000}s scanned)',flush=True)
            notified=now
        # Pace future work according to the wall time actually consumed.
        elapsed=now-started
        projected=elapsed*end/max(t,500)
        factor=min(12,max(1,projected/max(.1,stop-started))) if frames>3 else 1
        if t>=due:due=t+round(480*factor)
        gray=cv2.cvtColor(cv2.resize(frame,(256,144)),cv2.COLOR_BGR2GRAY)
        delta=cv2.absdiff(gray,last) if last is not None else None
        cut=delta is None or (delta.mean()>42 and (delta>35).mean()>.42)
        changed=cut or (delta>20).sum()>35
        segment=bisect_right(cuts,t)
        boundary=(segment!=shot if cuts else cut)
        shot=segment
        if boundary:
            if context:context.flush()
            tracker.reset()
            events.reset()
            sequences.reset()
            contacts.reset()
            text_dense=False
        if detector:tracker.step(gray)
        last=gray
        if reader and (pulse or cut or (changed and t-last_ocr>=450) or t-last_ocr>=3200):
            rows=reader.read(frame,stop,limit=max(3,round(9/factor)))
            outcomes.push(t,rows)
            history.push(t,rows,emit)
            text_dense=len(rows)>=4
            last_ocr=t
            oc+=1
        spare=stop-now>max(1.0,1.6*elapsed*(end-t)/max(500,t))
        if detector and time.monotonic()<stop and (pulse or (spare and changed and not text_dense) or boundary or cut or (context.prev and context.prev[4]>.55) or t-last_obj>=(850 if tracker.active or changed else 2200)):
            dets=detector.detect(frame)
            if text_dense:
                dets=[d for d in dets if d[0] not in ('book','tv','laptop','cell_phone') or d[1]>=.72]
            if not text_dense and time.monotonic()<stop:
                context.add(t,frame,detector.support,low_cost=factor>1.12)
            elif text_dense:context.flush()
            if spare and not text_dense and changed and dc%2==0 and time.monotonic()<stop:
                dets=refine(detector,frame,dets,tiles)
                tiles+=1
            tracker.update(t,dets,gray)
            if not text_dense and time.monotonic()<stop:
                tracks={i:(r['label'],r['box'].copy()) for i,r in tracker.active.items()
                        if r['hits'][-1][0]==t and (r['label']=='person' or len(r['hits'])>=4 or r['best']>=.75)}
                people=[(i,b) for i,(label,b) in tracks.items() if label=='person']
                faces=[]
                poses={}
                if people and spare:
                    faces=face_points(face_net,frame)
                    face_checks+=1
                    if pose_net is not None:
                        for i,b in sorted(people,key=lambda row:-row[1][2]*row[1][3])[:3]:
                            if time.monotonic()>=stop:break
                            try:
                                poses[i]=pose_net.read(frame,b,stop)
                            except Exception as exc:
                                print('Pose analysis failed:',exc,flush=True)
                                pose_net=None
                                pose_status='incompatible'
                                break
                scale=320/max(frame.shape[:2])
                size=tuple(max(1,round(v*scale)) for v in frame.shape[:2][::-1])
                scene=cv2.cvtColor(cv2.resize(frame,size),cv2.COLOR_BGR2GRAY)
                if boundary and spare:views.add(t,scene)
                poses=distinct(poses,tracks)
                retained+=len(poses)
                sequences.step(t,poses,scene.shape)
                contacts.step(t,poses,tracks,scene.shape)
                matched=events.update(t,scene,tracks,faces,poses)
                for i in matched:
                    tr=tracker.active[i]
                    tr['face_hits']=tr.get('face_hits',0)+1
            else:
                events.reset()
                sequences.reset()
                contacts.reset()
            last_obj=t
            dc+=1
    if context:context.flush()
    cap.release()
    tracker.reset()
    if not frames:raise RuntimeError('No usable recognition frames')
    complete=(n*1000/fps>=end-1000/fps or t>=end-500) and time.monotonic()<stop
    emit(t,'status',f'{"complete" if complete else "partial"} last_sample={t}ms frames={frames} OCR_frames={oc} '
         f'lines={reader.calls if reader else 0} cached={reader.hits if reader else 0} object_frames={dc} tiles={tiles} return_checks={extra} faces={face_checks} pose={pose_status} pose_calls={pose_net.calls if pose_net else 0} skeletons={retained}')


if __name__=='__main__':
    with open(sys.argv[1],'w',encoding='utf8') as dest:
        worker(json.load(sys.stdin),dest)
