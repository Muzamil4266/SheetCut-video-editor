"""Picks supporting images for a transcript. Pure math, no AI.
Preview (no video is rendered):

  python image_matcher.py "transcript.json"

Keep it next to edit_common.py.
"""
import argparse, json, math, re
from pathlib import Path

from edit_common import fmt_clock, load_transcript

FOLDER = r"C:\Shoby deathless laptop folder\SheetCut-video-editor\Supporting-images"

# never trigger a picture (brand names too: "Amazon" must not show a rainforest)
STOP = set("""a an the and or but if so of to in on at by for from with as is are was were be been being am do does
did done have has had i you he she it we they me my your his her its our their this that these those there here
what which who when where why how not no yes all some any more most other than then just also very can could will
would should may might must get got make made go went come true right well sometimes over last best point part
thing time way level amount every each few much many guess like new one two month months year years day days fact
choice mine choose lot bit end side top look sound life model system amazon ebay apple google""".split())

def is_literal(word, before, after):
    if word == "driving" and after in ("me", "us", "him", "her", "them"):  # "driving me nuts"
        return False
    if word == "track" and before in ("to", "i", "we", "you"):  # "to track my orders"
        return False
    return True


def singular(word):
    if word in ("glasses","news","series","business","this","his","was","has","does","its","yes"):return word
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith(("ches", "shes", "xes", "sses")):
        return word[:-2]
    if len(word) > 2 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def norm(phrase):
    return " ".join(singular(w) for w in re.findall(r"[^\W_]+", phrase.casefold()))


def load_index(folder):
    root=Path(folder).resolve()
    def records(name):
        p=root/name
        if not p.is_file():return []
        return json.loads(p.read_text(encoding='utf-8-sig'))
    clean=records('image_index_clean.json')
    def optional(name):
        try:return records(name)
        except (OSError,ValueError):
            print('Ignoring unreadable optional metadata',name)
            return []
    original={r['file']:r for r in optional('image_index.json') if isinstance(r,dict) and r.get('file')}
    log={r['file']:r for r in optional('downloads_log.json') if isinstance(r,dict) and r.get('file')}
    rows=clean if (root/'image_index_clean.json').is_file() else list(original.values())
    if not rows and not (root/'image_index_clean.json').is_file():
        raise ValueError('Choose the folder containing image_index_clean.json or image_index.json.')
    path=root/'blocked.txt'
    blocked={s.strip().casefold() for s in path.read_text(encoding='utf-8-sig').splitlines()} if path.exists() else set()
    lookup,info={},{}
    for r in rows:
        f=r.get('file','')
        if not f or Path(f).name!=f or f.casefold() in blocked or not r.get('usable',True):continue
        if not (root/f).is_file() or (root/f).resolve().parent!=root:continue
        extra=original.get(f,{})
        strong=r.get('strong') or r.get('objects') or []
        caption=norm(r.get('caption') or extra.get('caption') or '')
        keys={}
        for labels,weight in [(strong,5),(r.get('medium',[]),2),(r.get('weak',[]),.5),
                              (extra.get('objects',[]),3),(r.get('tags',[]),.5)]:
            for phrase in labels or []:
                k=norm(phrase)
                if k:keys[k]=max(weight,keys.get(k,0))
        concept=norm(log.get(f,{}).get('concept',''))
        if concept and any(concept.replace(' ','')==k.replace(' ','') and v>=3 for k,v in keys.items()):
            keys[concept]=5
        for key,value in list(keys.items()):
            if value>=3 and ' ' in key:keys[key.replace(' ','')]=value
        for key,value in keys.items():lookup.setdefault(key,{})[f]=value
        info[f]=dict(words={w for k,v in keys.items() if v>=2 for w in k.split()}-STOP,
                     caption=set(caption.split())-STOP,group=r.get('duplicate_of') or f)
    if rows and not info:print("No usable images found in this folder.")
    return lookup,info


def timed_words(seg):
    from speech28 import prepare
    return [(w['s'],w['w']) for row in prepare([seg]) for w in row['words']]


ALIASES={'plane':['airplane','aircraft'],'aeroplane':['airplane'],'aircraft':['airplane'],
         'phone':['smartphone','mobile phone'],'smartphone':['phone','mobile phone'],
         'mobile phone':['smartphone','phone'],'automobile':['car'],'bike':['bicycle'],
         'bulb':['light bulb'],'lightbulb':['light bulb'],'idea':['light bulb'],
         'reading':['book'],'money':['cash','coin'],'purchase':['shopping'],
         'deadline':['hourglass','clock'],'studying':['study','book'],'skyscraper':['city'],
         'dog':['puppy'],'puppy':['dog'],'computer':['laptop'],'writing':['pencil','notebook']}
AMBIGUOUS={'light','glass','bank','watch','fire','orange','mouse','note','face','hand','blue','red','white','black','table','paper','work'}
STOP.update('background wallpaper design style color beautiful close image photo view picture thing front small large'.split())


def candidates(transcript,lookup,info):
    from speech28 import prepare
    words=[]
    for seg in prepare(transcript):
        for w in seg['words']:
            for token in norm(w['w']).split():
                words.append((w['s'],w['e'],token))
    words.sort(key=lambda x:x[0])
    for i,(t,_,word) in enumerate(words):
        context={v for a,b,v in words[max(0,i-7):i+8] if abs(a-t)<=2300}-STOP
        before=words[i-1][2] if i else ''
        after=words[i+1][2] if i+1<len(words) else ''
        if not is_literal(word,before,after):continue
        if before in ('no','without','not'):continue
        parts=[]
        best={}
        for j in range(i,min(i+4,len(words))):
            if j>i and (words[j][0]-words[j-1][1]>350 or words[j][0]-t>1400):break
            parts.append(words[j][2])
            source=' '.join(parts)
            if source in STOP or not source:continue
            for key in [source]+ALIASES.get(source,[]):
                hits=lookup.get(key,{})
                for f,weight in hits.items():
                    data=info[f]
                    evidence=(context-set(parts)) & data['words']
                    if weight<2 or (weight<3 or key in AMBIGUOUS) and not evidence:continue
                    if source!=key and weight<3:continue
                    score=(weight+2.8*(len(parts)-1)+min(3,len(evidence))*1.8+
                           .35*len(context & data['caption'])+
                           .22*math.log(1+len(info)/len(hits))-(1.6 if source!=key else 0))
                    if score>best.get(f,{}).get('score',0):
                        best[f]=dict(t=t,word=source,key=key,via=source if source!=key else '',
                                     file=f,score=score)
        yield from sorted(best.values(),key=lambda c:(-c['score'],c['file']))[:12]


# Secondary vocabulary only. Strong metadata and phrase matches win.
TOPICS = """
pilot airline flying flight airplane aircraft airport jet plane aviation fly cockpit
travel vacation holiday tourist destination trip suitcase journey passport map
money salary payment earning income dollar price budget cash coin finance bank wallet
buy shopping order purchase sale store shop cart retail delivery
education school college student teacher lesson classroom study book learning exam university
writing note notebook pen pencil document journal diary
job employment career employee fired promotion office company business interview workplace
meeting team teamwork colleague presentation group discussion conference
programming developer software coding computer laptop keyboard code programmer
internet online website network browser wifi cloud server computer
smartphone phone mobile call screen app device notification
social media post video camera recording film photographer photo
wrong confusion confused question problem trouble concern worried person
angry arguing fight frustration angry upset
relaxed relaxing rest calm meditation peace nature
stress anxiety fear worried pressure nervous sad sadness upset crying
happy happiness smile joy laughing laugh fun excited
sleep tired bed bedroom night dream wake morning alarm
health sick medicine doctor hospital patient medical illness nurse
fitness workout training gym exercise sport running athlete
home house building apartment room furniture family
car vehicle transport traffic driving road highway truck bus
nature forest tree mountain landscape outdoor green park garden
sea water ocean beach wave river lake swimming
food cooking kitchen eating meal restaurant breakfast dinner chef
fashion clothes clothing outfit shirt dress uniform wearing
idea creative inspiration creativity innovation bulb thinking brain
time delay waiting deadline clock hourglass calendar schedule
energy electricity battery power charging cable charger
music song sound microphone audio recording headphones singer
friend friendship relationship love couple heart people together
weather rain storm snow sky cloud sunshine sunny wind
game gaming player console controller gamer
""".strip().splitlines()


def related(transcript,lookup,info):
    from collections import defaultdict
    from speech28 import prepare
    links=defaultdict(dict)
    for f,d in info.items():
        for term in d['words']:links[term][f]=2
        for term in d['caption']-AMBIGUOUS:links[term].setdefault(f,.6)
    topics=defaultdict(set)
    for line in TOPICS:
        tags=set(norm(line).split())
        for term in tags:topics[term].update(tags)
    for row in prepare(transcript):
        previous=''
        for w in row['words']:
            for token in norm(w['w']).split():
                before,previous=previous,token
                if before in ('without','no','not'):continue
                if token in STOP or len(token)<3:continue
                scores={}
                for alt in sorted(topics[token]|{token}):
                    for f,quality in links.get(alt,{}).items():
                        if alt!=token and quality<1:continue
                        if alt==token and (token in AMBIGUOUS or (quality<1 and len(links[alt])>max(3,len(info)*.08))):continue
                        score=quality+(1 if alt==token else 0)+.2/(1+len(links[alt]))
                        if score>scores.get(f,(0,''))[0]:scores[f]=(score,alt)
                for f,(score,alt) in sorted(scores.items(),key=lambda item:-item[1][0])[:20]:
                    yield dict(t=w['s'],word=token,key=alt,file=f,score=score,via='related')


def match(transcript,total_ms,folder=FOLDER):
    from collections import defaultdict
    from speech28 import prepare
    lookup,info=load_index(folder)
    if not info:raise ValueError('No usable indexed images. Check the folder and image filenames.')
    transcript=prepare(transcript)
    wanted=math.ceil(total_ms/5000)
    groups=defaultdict(list)
    for source in (candidates,related):
        for c in source(transcript,lookup,info):
            if 0<=c['t']<=total_ms-350:groups[c['t']//5000].append(c)
    picks=[]
    recent={}
    for bucket in sorted(groups):
        pool=groups[bucket]
        available=[c for c in pool if not picks or c['t']-picks[-1]['t']>=1400]
        if not available:continue
        latest=max((c['t'] for c in groups.get(bucket+1,[])),default=total_ms+5000)
        def rank(c):
            age=c['t']-recent.get(info[c['file']]['group'],-60000)
            value=c['score']-max(0,1-age/20000)*6
            value-=abs(c['t']-bucket*5000-2200)*.00031
            if latest-c['t']<1400:value-=30
            return (-value,c['t'],c['file'])
        available.sort(key=rank)
        chosen=dict(available[0])
        chosen['others']=list(dict.fromkeys(c['file'] for c in available
                              if c['t']==chosen['t'] and c['file']!=chosen['file']))[:5]
        recent[info[chosen['file']]['group']]=chosen['t']
        picks.append(chosen)
    for i,c in enumerate(picks):
        end=picks[i+1]['t']-100 if i+1<len(picks) else total_ms
        c['duration_ms']=min(2000,end-c['t'])
    return picks,wanted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("transcript")
    ap.add_argument("--folder", default=FOLDER)
    args = ap.parse_args()
    transcript = load_transcript(args.transcript)
    total_ms = max(s["e"] for s in transcript)
    picks, count = match(transcript, total_ms, args.folder)
    print(f"Video {fmt_clock(total_ms)} | wanted {count} images | picked {len(picks)}\n")
    for p in picks:
        how = f"{p['word']} -> {p['key']}" if p["via"] else p["key"]
        print(f"{fmt_clock(p['t']):>7}  {how:<28} {p['file']}   also: {', '.join(p['others']) or '-'}")
    out = Path(args.transcript).with_name("image_picks.json")
    out.write_text(json.dumps(picks, indent=1), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    import os, sys
    if os.environ.get("SHEETCUT_GUI") != "1":
        sys.exit("Please start by running sheetcut_gui.py")
    main()
