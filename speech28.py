"""Shared word clock for ASS and supporting images. All times in milliseconds."""
import bisect
from math import ceil
import re
import subprocess


def pauses(video):
    """Detect clear quiet intervals for sentence-only input, without a speech model."""
    cmd=['ffmpeg','-nostdin','-hide_banner','-nostats','-i',str(video),'-map','0:a:0','-vn',
         '-af','asetpts=PTS-STARTPTS,silencedetect=noise=-38dB:d=0.20','-f','null','-']
    proc=subprocess.run(cmd,stderr=subprocess.PIPE,stdout=subprocess.DEVNULL)
    if proc.returncode:return []
    events=re.findall(r'silence_(start|end):\s*([0-9.eE+-]+)',proc.stderr.decode(errors='replace'))
    result=[]
    a=None
    for kind,t in events:
        t=round(float(t)*1000)
        if kind=='start':a=t
        elif a is not None and t>a:
            result.append((a,t))
            a=None
    return result


def prepare(segments,video=None,has_audio=False):
    segments=[dict(row,words=[dict(s=row['s'],e=row['e'],w=row['text'])])
              if not row.get('words') and len(row['text'].split())==1 else row for row in segments]
    if not any(not row.get('words') for row in segments):return segments
    quiet=pauses(video) if video and has_audio else []
    ends=[b for a,b in quiet]
    print('Sentence-only times present. Estimating word positions within timed speech. '
          'Supply word timestamps for precise sync.')
    out=[]
    for seg in segments:
        if seg.get('words'):
            out.append(seg)
            continue
        a,b=seg['s'],seg['e']
        tokens=seg['text'].split()
        if not tokens or b<=a:continue
        spans=[]
        pos=a
        for j in range(bisect.bisect_right(ends,a),len(quiet)):
            lo,hi=quiet[j]
            if lo>=b:break
            if lo>pos:spans.append((pos,lo))
            pos=max(pos,hi)
        if pos<b:spans.append((pos,b))
        if sum(y-x for x,y in spans)<min(120,(b-a)*.25):spans=[(a,b)]
        lengths=[hi-lo for lo,hi in spans]
        weights=[max(2,len(t))**.65 for t in tokens]
        total=sum(weights)
        # Assign whole words to speech islands, never stretch one across a pause.
        boundaries=[]
        running=0
        active=sum(lengths)
        for length in lengths:
            running+=length
            boundaries.append(running/active)
        groups=[[] for _ in spans]
        running=0
        for i,weight in enumerate(weights):
            center=(running+.5*weight)/total
            k=bisect.bisect_left(boundaries,center)
            if i==0:k=0
            elif i==len(tokens)-1:k=len(spans)-1
            groups[k].append(i)
            running+=weight
        words=[]
        for (lo,hi),indices in zip(spans,groups):
            denom=sum(weights[i] for i in indices)
            t=lo
            for i in indices:
                end=t+(hi-lo)*weights[i]/denom
                words.append(dict(w=tokens[i],s=round(t),e=round(end)))
                t=end
        out.append(dict(seg,words=words,estimated=True))
    return out


def progressive(segments,start,end,speed,limit,escape):
    """Give each spoken word its own onset, keeping earlier context on screen."""
    stream=[]
    for row in prepare(segments):
        if row['e']<=start or row['s']>=end:continue
        for word in row['words']:
            a=max(start,word['s'])
            b=min(end,word['e'])
            token=escape(word['w'])
            if token and b>a:stream.append((a,b,token))
    stream.sort(key=lambda x:x[0])
    cues=[]
    prefix=[]
    previous=None
    for i,(a,b,token) in enumerate(stream):
        if previous is None or a-previous>=200 or len(prefix)>=limit or re.search(r'[.!?।]$',prefix[-1]):
            prefix=[]
        prefix.append(token)
        previous=b
        if i+1<len(stream):
            nxt=stream[i+1][0]
            if nxt-b<200:b=nxt
        # ASS has centisecond resolution. Never reveal a word before its onset.
        s=10*ceil((a-start)/speed/10)
        e=10*ceil((b-start)/speed/10)
        if e<=s:
            if i+1<len(stream):continue
            e=s+10
        cues.append(dict(s=s,e=e,words=[(w,e-s) for w in prefix],progressive=True))
    return cues
