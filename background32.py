"""Per-cue, offline person masks. No full-resolution frame cache."""
import ctypes as C
from pathlib import Path
import sys
import cv2
import numpy as np


class Matte:
    def __init__(self):
        import onnxruntime as ort
        root=Path(__file__).resolve().parent
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=2
        opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(root/'selfie32.onnx'),opts,providers=['CPUExecutionProvider'])
        self.key=self.session.get_inputs()[0].name
        dll=C.CDLL(str(root/('matte32.dll' if sys.platform=='win32' else 'matte32.so')))
        self.refine=dll.sc_refine
        self.refine.argtypes=[C.c_void_p]*3+[C.c_int]*2
        self.refine.restype=None

    def track(self,frames,size,mode,aspect,tmp):
        # Require a clear face and a substantial silhouette. Don't let a cut to
        # scenery turn the remainder of a cue into a full-screen still.
        if not frames or not any(f[2] for f in frames):return None
        W,H=size
        if mode=='adaptive':
            # Decide once per cue, avoiding layout changes when the speaker moves.
            boxes=[max(b,key=lambda r:r[2]*r[3]) for _,_,b in frames if b]
            top=float(np.median([y/H for x,y,w,h in boxes]))
            width=float(np.median([w/W for x,y,w,h in boxes]))
            mode='upper' if top>.4 or (aspect>1.28*W/H and width<.62) else 'full'
        hist=np.zeros((256,256),np.float32)
        alpha=np.empty_like(hist,dtype=np.uint8)
        masks={}
        valid=0
        reset=True
        for ms,frame,boxes in frames:
            blob=cv2.dnn.blobFromImage(frame,1/255.,(256,256),swapRB=True)
            prob=self.session.run(None,{self.key:blob})[0].reshape(256,256)
            area=cv2.countNonZero((prob>.65).astype('uint8'))/65536
            if not (.045<area<.97):
                masks[ms]='off.png'
                reset=True
                continue
            for x,y,w,h in boxes:
                # Keep a solid face core even on glasses and low-confidence skin.
                cx,cy=round((x+w*.5)*256/W),round((y+h*.5)*256/H)
                cv2.ellipse(prob,(cx,cy),(round(w*145/W),round(h*145/H)),0,0,360,1.,-1)
            prob=cv2.GaussianBlur(cv2.dilate(prob,None),(5,5),.9)
            self.refine(prob.ctypes.data,hist.ctypes.data,alpha.ctypes.data,int(mode=='upper'),int(reset))
            reset=False
            filename=f'm_{ms}.png'
            write_png(Path(tmp)/filename,alpha)
            masks[ms]=filename
            valid+=1
        return (mode,masks) if valid>=len(frames)*.6 else None


def write_png(path,alpha):
    ok,data=cv2.imencode('.png',alpha,[cv2.IMWRITE_PNG_COMPRESSION,1])
    if not ok:raise RuntimeError('Mask encoding failed')
    path.write_bytes(data.tobytes())


def mask_track(cards,total,tmp):
    root=Path(tmp)
    write_png(root/'off.png',np.zeros((256,256),np.uint8))
    write_png(root/'on.png',np.full((256,256),255,np.uint8))
    cues={0:'off.png',total:'off.png'}
    for c in cards:
        cues[c['start']]='off.png' if 'masks' in c else 'on.png'
        cues.update(c.get('masks',{}))
        cues[c['end']]='off.png'
    times=sorted(cues)
    lines=['ffconcat version 1.0']
    for i,t in enumerate(times):
        lines.extend([f"file '{cues[t]}'",'option framerate 1000'])
        if i+1<len(times):lines.append(f'duration {(times[i+1]-t)/1000:.3f}')
    (root/'masks.ffconcat').write_text('\n'.join(lines)+'\n',encoding='ascii')


def filters(W,H,ass):
    # Use the original video as master clock, including variable frame rate.
    sub=f',subtitles=filename={ass}' if ass else ''
    return ('[0:v]split[base][clock];[clock][1:v]overlay=eof_action=pass:repeatlast=0[paint];'
            f'[2:v]scale={W}:{H}:flags=bilinear,format=gray[alpha];'
            '[paint][alpha]alphamerge[layer];[base][layer]overlay=eof_action=pass:repeatlast=0,'
            'scale=trunc(iw/2)*2:trunc(ih/2)*2'+sub+',format=yuv420p[vout]')
