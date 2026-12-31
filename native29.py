"""Bounded audio passes and native card rasterization for SheetCut."""
import ctypes as C
from pathlib import Path
import subprocess, sys
import numpy as np

lib=C.CDLL(str(Path(__file__).resolve().with_name('editor29.dll' if sys.platform=='win32' else 'editor29.so')))
if lib.sc_editor_version()!=29: raise RuntimeError('Wrong SheetCut native library')
P,I=C.c_void_p,C.c_int
for fn,args in [(lib.sc_meter,[P,I,I,P]),(lib.sc_curve,[P,P,P,I,C.c_double,P]),
                (lib.sc_gain,[P,I,I,P,I,C.c_longlong]),(lib.sc_card,[P,I,I,P]+[I]*7)]:
    fn.argtypes=args
    fn.restype=None

def draw(rgb,W,H,c):
    a=np.ascontiguousarray(rgb,dtype=np.uint8)
    if a.ndim!=3 or a.shape[2]!=3:raise ValueError('Expected RGB image')
    out=np.zeros((H,W,4),np.uint8)
    lib.sc_card(a.ctypes.data,a.shape[1],a.shape[0],out.ctypes.data,W,H,
                c['x'],c['y'],c['w'],c['h'],c['border'])
    return out

STRIDE=9600
def analyze(tmp,args,n,dest=None):
    cmd=['ffmpeg','-nostdin','-v','error',*args,'-map','0:a:0','-vn','-t',str(n/10),
         '-ac','2','-ar','48000','-f','f32le','-']
    result=np.zeros((n,2),np.float64)
    with subprocess.Popen(cmd,cwd=tmp,stdout=subprocess.PIPE) as proc:
        for i in range(0,n,50):
            size=min(50,n-i)*STRIDE*4
            raw=proc.stdout.read(size)
            if i==0 and not raw and dest is not None:
                raise ValueError('Music is empty or starts beyond the selected audio.')
            raw=raw.ljust(size,b'\0')
            a=np.frombuffer(raw,dtype='<f4')
            lib.sc_meter(a.ctypes.data,len(a),STRIDE,result[i:].ctypes.data)
            if dest is not None:dest.write(raw)
        proc.stdout.read()
        if proc.wait(): raise RuntimeError('FFmpeg audio analysis failed')
    return result

def prepare_music(tmp,path,total,bgm,rows,mutes):
    n=max(1,int(np.ceil(total*10)))
    v=analyze(tmp,['-f','concat','-safe','0','-i','list.txt'],n)
    raw=Path(tmp).resolve()/'adaptive.f32'
    loop=['-stream_loop','-1'] if bgm.get('loop',True) else []
    with raw.open('wb') as dest:
        m=analyze(tmp,loop+['-i',str(path),'-ss',str(bgm.get('start_ms',0)/1000)],n,dest)
    mask=np.zeros(n,np.uint8)
    for row in rows:
        for w in row.get('words') or [row]:
            mask[max(0,w['start_ms']//100):(w['end_ms']+99)//100]=1
    if not rows:
        mask[:]=v[:,0]>max(1e-6,np.percentile(v[:,0],90)*.015)
    active=v[(mask>0)&(v[:,0]>1e-6),0]
    ref=np.sqrt(np.median(active)) if len(active) else .08
    for a,b in mutes:mask[int(a*10):int(np.ceil(b*10))]|=2
    g=np.zeros(n,np.float64)
    lib.sc_curve(v.ctypes.data,m.ctypes.data,mask.ctypes.data,n,ref,g.ctypes.data)
    with raw.open('r+b') as f:
        for i in range(0,n,100):
            a=np.frombuffer(bytearray(f.read(100*STRIDE*4)),dtype='<f4')
            lib.sc_gain(a.ctypes.data,len(a),STRIDE,g.ctypes.data,n,i*STRIDE)
            f.seek(-a.nbytes,1)
            f.write(a)
    print(f'[music] {n} windows, reference RMS {ref:.4f}, speech target -6.02 dB')
    return raw
