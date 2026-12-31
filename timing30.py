"""SheetCut source clock. Energy is evidence of activity, never a transcript."""
from pathlib import Path
import bisect,ctypes as C,subprocess,sys,statistics
import numpy as np

class Quiet(list):
    pass

def scan(video):
    lib=C.CDLL(str(Path(__file__).resolve().with_name('align30.dll' if sys.platform=='win32' else 'align30.so')))
    lib.energy30.argtypes=[C.c_void_p,C.c_int,C.c_void_p]
    lib.activity30.argtypes=[C.c_void_p,C.c_int,C.c_float,C.c_void_p]
    lib.energy30.restype=lib.activity30.restype=None
    cmd=['ffmpeg','-v','error','-nostdin','-i',str(video),'-map','0:a:0','-vn',
         '-ac','1','-ar','16000','-f','s16le','-']
    blocks=[]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as proc:
        while True:
            chunk=proc.stdout.read(320*1000)
            if not chunk:break
            samples=np.frombuffer(chunk,dtype='<i2')
            p=np.empty(len(samples)//160,np.float32)
            lib.energy30(samples.ctypes.data,len(p),p.ctypes.data)
            blocks.append(p)
        if proc.wait() or not blocks:raise ValueError('Could not decode speech audio')
    power=np.concatenate(blocks)
    if not len(power):return []
    noise,high=np.percentile(power,[10,90])
    threshold=max(110,min(high*.08,max(noise*5,high*.0063)))
    mask=np.empty(len(power),np.uint8)
    lib.activity30(power.ctypes.data,len(power),threshold,mask.ctypes.data)
    edges=np.flatnonzero(np.diff(np.r_[1,mask,1])).reshape(-1,2)
    quiet=Quiet((int(a)*10,int(b)*10) for a,b in edges)
    quiet.clock=np.r_[0,np.cumsum(mask,dtype=np.int64)*10]
    quiet.power=power
    return quiet

def realign(rows,quiet,notes):
    rows=[dict(r) for r in rows]
    clock=getattr(quiet,'clock',None)
    def active(t):
        if clock is None:return t
        return int(clock[min(len(clock)-1,max(0,t//10))])
    count=[len(r['text'].split()) for r in rows]
    # Approximate speaking effort. A series of short words generally takes
    # less time than the same count of longer words.
    units=[sum(min(1.65,max(.65,(len(w.strip(".,!?"))/4)**.5)) for w in r["text"].split()) for r in rows]
    def span(i):return rows[i]['e']-rows[i]['s']
    def fast(i):return not rows[i].get('words') and count[i]>=4 and span(i)<count[i]*125
    ends=[b for a,b in quiet]
    i=0
    while i<len(rows):
        if not fast(i):
            i+=1
            continue
        j=i+1
        while j<len(rows) and fast(j) and 0<=rows[j]['s']-rows[j-1]['e']<500:j+=1
        sample=[(active(r['e'])-active(r['s']))/units[k] for k in range(max(0,i-18),min(len(rows),j+18))
                for r in [rows[k]] if count[k]>=5 and 140<=span(k)/count[k]<=500]
        pace=max(160,min(370,statistics.median(sample) if sample else 250))
        first=i
        def loose(k):
            return not rows[k].get('words') and span(k)>max(2500,count[k]*pace*1.65)
        if i and loose(i-1) and 0<=rows[i]['s']-rows[i-1]['e']<=500:first-=1
        elif j<len(rows) and loose(j) and 0<=rows[j]['s']-rows[j-1]['e']<=500:j+=1
        a,b=rows[first]['s'],rows[j-1]['e']
        n=sum(count[first:j])
        if first==i and all(fast(k) for k in range(i,j)):
            a=min(a,max(rows[i-1]['e'] if i else 0,b-int(n*pace)))
            b=min(rows[j]['s'] if j<len(rows) else (len(clock)-1)*10 if clock is not None else b,
                  max(b,a+int(n*pace)))
        if b-a<130*n:
            notes.append(f'{a/1000:.2f}s: unusually fast speech, insufficient spare time. Check transcript.')
            i=j
            continue
        duration=active(b)-active(a)
        rate=min(duration/sum(units[first:j]),pace)
        # Prefer long pauses near expected phrase ends. Leave excess speech uncovered
        # only when a pause also supports a possible missing sentence.
        candidates=quiet[bisect.bisect_right(ends,a):bisect.bisect_right(ends,b)]
        start=a
        remain=n
        for k in range(first,j):
            remain-=count[k]
            low=start+count[k]*130
            high=b-remain*130
            target=rate*units[k]
            best=None
            for left,right in candidates:
                if right>high or active(left)-active(start)>1.4*target:break
                if left<low or right>high or right-left<260:continue
                if not remain and (b-right<1200 or active(b)-active(right)<1000):continue
                error=abs(active(left)-active(start)-target)/max(target,1)
                if error>.39:continue
                score=error-.48*min(1,(right-left)/900)
                if best is None or score<best[0]:best=(score,left,right)
            if best is not None:
                _,stop,nxt=best
            elif remain:
                stop=nxt=max(low,min(high,round(start+(b-start)*count[k]/(remain+count[k]))))
            else:stop=nxt=b
            rows[k].update(s=start,e=stop,estimated=True)
            if best and count[k]>=6:
                observed=(active(stop)-active(start))/units[k]
                rate=.55*rate+.45*observed
            start=nxt
        notes.append(f'{a/1000:.2f}s: adjusted fast transcript entries {first+1}-{j}. Review timing.')
        i=j
    if clock is not None:
        end=(len(clock)-1)*10
        cursor=0
        for r in rows+[dict(s=end,e=end)]:
            if r['s']-cursor>=1200 and active(r['s'])-active(cursor)>=850:
                p=quiet.power[cursor//10:r['s']//10]
                if len(p) and np.percentile(p,90)>3*np.percentile(p,20):
                    notes.append(f'{cursor/1000:.2f}-{r["s"]/1000:.2f}s: possible missing speech (audio activity without text).')
            cursor=max(cursor,r['e'])
    return rows

def stabilize(words,a,b,floor=80):
    gap=min(floor,(b-a)//len(words))
    if gap<1:return
    right=b
    for w in reversed(words):
        w['s']=min(w['s'],right-gap)
        right=w['s']
    left=a
    for w in words:
        w['s']=max(left,w['s'])
        left=w['s']+gap
    for w,nxt in zip(words,words[1:]+[dict(s=b)]):
        w['e']=min(nxt['s'],max(w['e'],w['s']+gap))


def write_review(path,notes):
    review=Path(path).with_suffix('.alignment.txt')
    lines=['SheetCut 3.0 | Review times refer to the original video, in seconds.',
           'Words within sentence-only entries are estimated. Audio activity can also be music or noise.',
           'Missing words cannot be recovered by timing analysis.','']
    review.write_text('\n'.join(lines+(notes or ['No suspicious intervals detected.']))+'\n',encoding='utf-8')
    print('Timing review:',review)
