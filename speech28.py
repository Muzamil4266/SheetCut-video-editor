"""Shared word clock for ASS and supporting images. All times in milliseconds."""
import bisect
from math import ceil
import re
import subprocess


def pauses(video):
    from timing30 import scan
    return scan(video)


def prepare(segments,video=None,has_audio=False,report=None):
    from timing30 import realign,stabilize
    if not segments:return []
    quiet=pauses(video) if video and has_audio else []
    notes=[]
    if video:
        segments=realign(segments,quiet,notes)
        for note in notes:print('[alignment]',note)
        if report is not None:report.extend(notes)
    segments=[dict(row,words=[dict(s=row['s'],e=row['e'],w=row['text'])])
              if not row.get('words') and len(row['text'].split())==1 else row for row in segments]
    if not any(not row.get('words') for row in segments):return segments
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
        stabilize(words,a,b)
        out.append(dict(seg,words=words,estimated=True))
    return out


def progressive(segments,start,end,speed,limit,escape,fps=30):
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
    # Share a cue if adjacent onsets cannot both survive ASS and frame quantization.
    minimum=max(50,10*ceil(100/max(1,fps)))
    finish=10*ceil((end-start)/speed/10)
    merged=[]
    for a,b,token in stream:
        onset=10*ceil((a-start)/speed/10)
        if merged and (onset-merged[-1][3]<minimum or finish-onset<minimum and finish-merged[-1][3]<2*minimum):
            x,y,t,u=merged[-1]
            merged[-1]=(x,max(y,b),t+' '+token,u)
        else:merged.append((a,b,token,min(onset,max(0,finish-minimum))))
    stream=merged
    cues=[]
    prefix=[]
    previous=None
    for i,(a,b,token,s) in enumerate(stream):
        if previous is None or a-previous>=200 or len(prefix)>=limit or re.search(r'[.!?।]$',prefix[-1]):
            prefix=[]
        prefix.append(token)
        previous=b
        if i+1<len(stream):
            nxt=stream[i+1][0]
            if nxt-b<200:b=nxt
        boundary=stream[i+1][3] if i+1<len(stream) else finish
        e=min(boundary,max(s+minimum,10*ceil((b-start)/speed/10)))
        cues.append(dict(s=s,e=e,words=[(w,e-s) for w in prefix],progressive=True))
    return cues


def repair(rows,duration):
    """Recover collapsed phone timestamps within neighbouring anchors."""
    import difflib
    i=0
    while i<len(rows):
        row=rows[i]
        if row['e']>row['s']:
            i+=1
            continue
        j=i+1
        while j<len(rows) and rows[j]['e']<=rows[j]['s']:j+=1
        stop=rows[j]['s'] if j<len(rows) else duration or rows[j-1]['s']
        if duration:stop=min(stop,duration)
        count=sum(len(r['text'].split()) for r in rows[i:j])
        a=max(row['s'],rows[i-1]['e'] if i else 0)
        b=min(stop,max(rows[j-1]['s']+300,a+count*320))
        first=i
        if b-a<100*count:
            a=rows[i-1]['e'] if i else 0
            if b-a<100*count and i and not rows[i-1].get('words'):
                first=i-1
                a=rows[first]['s']
        if b-a<10*(j-first):
            raise ValueError(f'No time available for transcript entry {i+1}. Check video length and timestamps.')
        print(f'WARNING: estimated {j-i} collapsed caption times using {a}..{b} ms')
        weights=[len(r['text'].split()) for r in rows[first:j]]
        total=sum(weights)
        used=0
        for r,weight in zip(rows[first:j],weights):
            r.update(s=a+round((b-a)*used/total),e=a+round((b-a)*(used+weight)/total),estimated=True)
            r.pop('words',None)
            used+=weight
        i=j
    for row in rows:
        if not row.get('words'):continue
        tokens=row['text'].split()
        words=row['words']
        def canon(t):return re.sub(r'[^\w]','',t.casefold())
        if (len(tokens)==len(words) and all(row['s']<=w['s']<w['e']<=row['e'] and
                canon(w['w'])==canon(tok) for w,tok in zip(words,tokens))):
            for w,tok in zip(words,tokens):w['w']=tok
            continue
        matches=difflib.SequenceMatcher(None,[canon(t) for t in tokens],
                  [canon(w['w']) for w in words],autojunk=False)
        fixed=[]
        prev=row['s']
        for x,y,n in matches.get_matching_blocks():
            for k in range(n):
                w=words[y+k]
                if prev+10*(x+k-len(fixed))<=w['s']<w['e']<=row['e']-10*(len(tokens)-x-k-1):
                    fixed.extend(_gap(tokens[len(fixed):x+k],prev,w['s']))
                    fixed.append(dict(w,w=tokens[x+k]))
                    prev=w['e']
        fixed.extend(_gap(tokens[len(fixed):],prev,row['e']))
        print('WARNING: repaired incomplete word timings at',row['s'],'ms')
        row.update(words=fixed,estimated=True)
    if duration and any(r['s']>=duration for r in rows):
        raise ValueError('Transcript starts beyond this video. Check the timing units or select the matching file.')
    if duration and rows[-1]['e']<duration*.75:
        print('WARNING: transcript ends early. Check that the pasted text covers all speech.')
    return rows


def _gap(tokens,a,b):
    return [dict(w=w,s=a+round((b-a)*i/len(tokens)),e=a+round((b-a)*(i+1)/len(tokens)))
            for i,w in enumerate(tokens)]
