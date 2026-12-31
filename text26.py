"""Label repeated caption lanes, recurring lettering and nearby transcript matches."""
import re
import json
from bisect import bisect_right
from collections import Counter,deque


def clean(s):
    return ''.join(c for c in s.casefold() if c.isalnum())[:160]


def organize(rows,speech):
    records=[]
    lanes=Counter()
    for t,msg in sorted(rows):
        match=re.match(r'^\d+ @(\d+),(\d+) [\d.]+ (".*)',msg)
        if not match:return rows
        x,y=int(match[1]),int(match[2])
        try:key=clean(json.JSONDecoder().raw_decode(match[3])[0])
        except ValueError:return rows
        records.append((t,msg,x,y,key))
        if abs(x-50)<=7 and len(key)>=6:lanes[y]+=1
    lane,n=lanes.most_common(1)[0] if lanes else (-99,0)
    starts=[s['s'] for s in speech]
    out=[]
    recent=deque(maxlen=32)
    clusters=[]
    for t,msg,x,y,key in records:
        caption=n>=4 and abs(y-lane)<=2 and abs(x-50)<=9
        numeric=any(c.isdigit() for c in key)
        if caption and len(key)>=12 and not numeric and any(
            0<t-u<=1400 and abs(x-a)<=3 and abs(y-b)<=2 and
            len(k)==len(key)+1 and k.endswith(key)
            for u,a,b,k in recent):continue
        recent.append((t,x,y,key))
        tags=['caption?'] if caption else []
        if len(key)>=5:
            end=bisect_right(starts,t+500)
            for s in speech[max(0,end-12):end]:
                if s['e']<t-500:continue
                spoken=clean(s['text'])
                if key==spoken or (len(key)>=9 and key in spoken):
                    tags.append(f"speech@{s['s']}-{s['e']}")
                    break
        if not caption and not numeric and 3<=len(key)<=10:
            clusters=[g for g in clusters if t-g[-1][0]<=12000][-48:]
            for group in clusters:
                if any(key.endswith(k) or k.endswith(key) or
                       (min(len(k),len(key))>=5 and k[1:]==key[1:])
                       for _,k,_ in group[-6:]):break
            else:
                group=[]
                clusters.append(group)
            group.append((t,key,len(out)))
        out.append((t,msg.rstrip()+(' ['+', '.join(tags)+']' if tags else '')+'\n'))
        if not caption and not numeric and 3<=len(key)<=10 and len(group)==3:
            for _,_,idx in group:
                ts,line=out[idx]
                out[idx]=(ts,line.rstrip()+' [recurring lettering?]\n')
        elif not caption and not numeric and 3<=len(key)<=10 and len(group)>3:
            out[-1]=(t,out[-1][1].rstrip()+' [recurring lettering?]\n')
    return out
