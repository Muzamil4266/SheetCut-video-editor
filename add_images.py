"""Adds supporting image cards to a finished (or any) video. No AI.

  python add_images.py                 (pickers: video, transcript, images folder)
  python add_images.py --preview       (only show time / word / image / position)

Needs: edit_common.py, image_matcher.py and face_detection_yunet*.onnx in the same folder.
"""
import argparse, re, subprocess, sys, tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from edit_common import fmt_clock, load_transcript, probe_video
from image_matcher import FOLDER, match

# Keep the lower part clear even when captions are already baked into the video.
CAPTION_ZONE = .625


def _ass_ms(ts):
    h, m, s = ts.strip().split(":")
    sec, cs = (s.split(".") + ["0"])[:2]
    return ((int(h) * 60 + int(m)) * 60 + int(sec)) * 1000 + int(cs.ljust(2, "0")[:2]) * 10


def load_ass_transcript(ass_path):
    """Parse Dialogue lines from an .ass file into transcript segments for image_matcher."""
    out = []
    prefix=""
    for line in Path(ass_path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10:
            continue
        style = parts[3].strip()
        if style == "Ttl":
            continue
        s, e = _ass_ms(parts[1]), _ass_ms(parts[2])
        txt = re.sub(r"\{[^}]*\}", "", parts[9])
        txt = txt.replace("\\N", " ").replace("\\n", " ").strip()
        if parts[4].strip()=="SCword":
            shown=txt
            if prefix and txt.startswith(prefix+" ") and out and out[-1]["e"]==s:
                txt=txt[len(prefix)+1:]
            prefix=shown
        else:prefix=""
        if txt and e > s:
            out.append({"s": s, "e": e, "text": txt})
    return sorted(out, key=lambda x: x["s"])


def pick():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    v = filedialog.askopenfilename(title="1. Select the video", filetypes=[("Video", "*.mp4 *.mkv *.mov *.webm *.avi *.m4v")])
    if not v:
        return None, None, None
    ass = filedialog.askopenfilename(title="2. Select .ass captions file (Cancel to skip)", filetypes=[("ASS Subtitles", "*.ass"), ("All", "*.*")])
    f = filedialog.askdirectory(title="3. Select the supporting images folder", initialdir=FOLDER)
    return v, (ass or None), (f or None)


def face_detector():
    models = sorted(Path(__file__).parent.glob("face_detection_yunet*.onnx"))
    if not models:
        raise FileNotFoundError(f"YuNet model not found. Place face_detection_yunet*.onnx in {Path(__file__).parent}")
    return cv2.FaceDetectorYN.create(str(models[0]), "", (320, 180), score_threshold=0.6)


def look(video, t_s, total_s, size, detector, duration=2.0, capture=None, frames=None):
    """Decode every frame during this inset, including a one-frame safety margin."""
    edges,faces=[],[]
    fps=capture.get(cv2.CAP_PROP_FPS) or 30
    start=max(0,t_s-1/fps)
    if not capture.set(cv2.CAP_PROP_POS_MSEC,start*1000):
        raise RuntimeError('Could not seek for face analysis')
    detector.setInputSize(size)
    for i in range(int((duration+.2)*max(fps,120))+10):
        ok,bgr=capture.read()
        if not ok:break
        at=capture.get(cv2.CAP_PROP_POS_MSEC)/1000
        if at<=0:at=start+i/fps
        if at>t_s+duration+1/fps:break
        frame=cv2.resize(bgr,size,interpolation=cv2.INTER_AREA)
        if i%5==0:edges.append(cv2.Canny(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),60,160)/255.)
        found=detector.detect(frame)[1]
        if frames is not None and t_s-1e-6<=at<t_s+duration:
            # FFmpeg framesync picks the last timestamp at or before the frame.
            ms=max(round(t_s*1000),int(at*1000+1e-5))
            if ms<round((t_s+duration)*1000):
                frames.append((ms,frame,[] if found is None else found[:,:4].tolist()))
        for f in (found if found is not None else []):
            x,y,w,h=f[:4]
            faces.append((x-.22*w,y-.33*h,x+1.22*w,y+1.25*h))
    if not edges:return np.zeros(size[::-1]),[(0,0,*size)]
    return np.mean(edges, axis=0), faces


def place(busy,faces,img_w,img_h,last):
    """Prefer a prominent, fixed insert for the entire spoken cue."""
    H,W=busy.shape
    portrait=H>=W
    mx,my=round(.04*W),round(.04*H)
    bottom=int(CAPTION_ZONE*H)
    # Scale both dimensions together. A square or tall photo hits the height
    # limit first, so shrinking the width limit alone wouldn't find a fit.
    scale=min((W-2*mx if portrait else W*.36)/img_w, H*.48/img_h)
    for factor in (1.,.92,.84,.76,.68,.60,.52,.43,.38):
        w,h=round(img_w*scale*factor),round(img_h*scale*factor)
        if min(w,h)<2:break
        target=min(bottom-h,round(.48*H-h/2))
        options=[]
        for side,x in [('center',(W-w)//2),('left',mx),('right',W-mx-w)]:
            # Best vertical position in every free gap is either the target,
            # the top margin, or immediately below an obstructing face.
            blocks=[(t,b) for l,t,r,b in faces if x<r and x+w>l]
            ys={my,target,bottom-h}
            ys.update(int(np.ceil(b)) for t,b in blocks if my<b<=bottom-h)
            for y in sorted(ys):
                if y<my or y+h>bottom:continue
                if any(y<b and y+h>t for t,b in blocks):continue
                clutter=float(np.mean(busy[y:y+h,x:x+w]))
                cost=abs(y-target)/H+.08*clutter
                if portrait:
                    cost+=.12*(side!='center')
                else:
                    cost+=.16*(side=='center')+.025*(side==last)
                options.append((cost,side,x,y,w,h))
        if options:return min(options)
    return None


def overlay_track(cards,W,H,total,tmp):
    """A single timed transparent PNG stream avoids a decoder per image."""
    root=Path(tmp)
    blank=Image.new('RGBA',(W,H),(0,0,0,0))
    blank.save(root/'blank.png')
    cues={0:'blank.png',total:'blank.png'}
    for index,c in enumerate(cards):
        png=f'side_{index}.png'
        from native29 import draw
        with Image.open(c['src']) as im:
            pic=ImageOps.exif_transpose(im).convert('RGB')
            if 'masks' in c:
                height=H if c['pos']=='full' else int(.625*H+1)
                layer=blank.copy()
                layer.paste(ImageOps.fit(pic,(W,height),method=Image.Resampling.LANCZOS))
            else:
                pic.thumbnail((2*c['w'],2*c['h']))
                layer=Image.fromarray(draw(pic,W,H,c))
            layer.save(root/png,compress_level=1)
        cues[c['start']]=png
        cues[c['end']]='blank.png'
    lines=['ffconcat version 1.0']
    times=sorted(cues)
    for i,t in enumerate(times):
        lines.extend([f"file '{cues[t]}'",'option framerate 1000'])
        if i+1<len(times):lines.append(f'duration {(times[i+1]-t)/1000:.3f}')
    (root/'cards.ffconcat').write_text('\n'.join(lines)+'\n',encoding='ascii')


def build_filter(ass_name=None):
    sub=f',subtitles=filename={ass_name}' if ass_name else ''
    return ('[0:v][1:v]overlay=0:0:eof_action=pass:repeatlast=0,'
            'scale=trunc(iw/2)*2:trunc(ih/2)*2'+sub+',format=yuv420p[vout]')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("transcript", nargs="?")
    ap.add_argument("--folder", default=None)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--ass", default=None)
    ap.add_argument("--timing-ass",default=None)
    ap.add_argument('--placement',choices=['adaptive','full','upper','classic'],default='adaptive')
    args = ap.parse_args()

    video, tpath, folder = args.video, args.transcript, args.folder or FOLDER
    ass_picked = args.timing_ass or args.ass
    if not video:
        video, ass_picked, folder = pick()
        if not (video and folder):
            sys.exit("Cancelled.")
    video, folder = Path(video).resolve(), Path(folder)
    if args.ass and not Path(args.ass).is_file():raise FileNotFoundError(args.ass)
    meta = probe_video(video)
    W, H, total = meta["width"], meta["height"], meta["duration_ms"]
    if tpath:
        transcript = load_transcript(tpath, total)
    elif ass_picked:
        transcript = load_ass_transcript(ass_picked)
        print(f"Derived {len(transcript)} caption segments from {Path(ass_picked).name}")
    else:
        sibling_ass = video.with_suffix(".ass")
        if sibling_ass.exists():
            ass_picked = str(sibling_ass)
            transcript = load_ass_transcript(sibling_ass)
            print(f"Using sibling captions: {sibling_ass.name} ({len(transcript)} segments)")
        else:
            sys.exit("No .ass captions file provided, so there is no text to match images against.")
    if not transcript:
        sys.exit("No caption dialogue lines found in the .ass file.")
    if max(s["e"] for s in transcript) > total + 3000:
        print("WARNING: captions are longer than the video. Are they for THIS video?")

    if (tpath or ass_picked) and any(not r.get("words") for r in transcript):
        from speech28 import prepare
        transcript=prepare(transcript,video,meta["has_audio"])
    picks, wanted = match(transcript, total, folder)
    if not picks:print("No relevant indexed images matched the timed words.")
    aw = max(64,round(480*W/max(W,H)))
    size = (aw, int(round(H * aw / W / 2)) * 2)
    k = W / aw  # analysis pixels -> video pixels
    cv2.setNumThreads(2)
    detector = face_detector() if picks else None
    border = max(3, int(0.006 * min(W, H)))

    with tempfile.TemporaryDirectory() as tmp:
        cards, last = [], None
        matte=None
        if picks and args.placement!='classic':
            from background32 import Matte
            matte=Matte()
        capture=cv2.VideoCapture(str(video))
        try:
            for p in picks:
                frames=[] if matte else None
                busy, faces = look(video, p["t"]/1000, total/1000, size, detector,p["duration_ms"]/1000,capture,frames)
                spot=None
                track=None
                readable=[]
                for file in [p['file']]+p['others']:
                    src=folder/file
                    try:
                        with Image.open(src) as im:
                            iw,ih=ImageOps.exif_transpose(im).size
                    except (OSError,ValueError):
                        print("Unreadable image",src.name)
                        continue
                    if matte and not readable:
                        track=matte.track(frames,size,args.placement,iw/ih,tmp)
                        if track:
                            name,masks=track
                            cards.append(dict(src=src,start=p['t'],end=p['t']+p['duration_ms'],
                                              pos=name,masks=masks))
                            print(f"{p['t']} ms  {p['word']} -> {file}  behind person ({name})")
                            break
                    readable.append((src,iw,ih))
                    spot=place(busy,faces,iw,ih,last)
                    if spot:
                        p['file']=file
                        break
                if track:continue
                if not spot and readable and p['duration_ms']>1100:
                    busy,faces=look(video,p["t"]/1000,total/1000,size,detector,1.,capture)
                    for src,iw,ih in readable:
                        spot=place(busy,faces,iw,ih,last)
                        if spot:
                            p.update(file=src.name,duration_ms=1000)
                            break
                if not spot:
                    print(f"{fmt_clock(p['t']):>7}  {p['word']:<14} skipped: no readable image with a safe position")
                    continue
                _, name, x, y, cw, ch = spot
                last = name
                cards.append(dict(src=src,w=int(cw*k),h=int(ch*k),border=border,
                                  start=p["t"],end=p["t"]+p["duration_ms"],
                                  x=int(x*k),y=int(y*k),pos=name))
                print(f"{p['t']} ms  {p['word']} -> {p['key']}  {p['file']}  {name}")
        finally:
            capture.release()
        print(f"\nWanted {wanted}, placed {len(cards)}.")
        if args.preview or (not cards and not args.ass):
            return

        out = video.with_name(video.stem + "_images.mp4")
        n = 2
        while out.exists():
            out = video.with_name(f"{video.stem}_images_{n}.mp4")
            n += 1
        cmd = ["ffmpeg", "-y", "-v", "error", "-stats", "-i", str(video)]
        overlay_track(cards,W,H,total,tmp)
        cmd+=["-f","concat","-safe","0","-i","cards.ffconcat"]
        ass_src = Path(args.ass) if args.ass else None
        ass_name = None
        if args.ass and ass_src and ass_src.exists():
            ass_name = "captions.ass"
            (Path(tmp) / ass_name).write_bytes(ass_src.read_bytes())
            print(f"Captions on top: {ass_src.name}")
        graph=build_filter(ass_name)
        if any('masks' in c for c in cards):
            from background32 import filters,mask_track
            mask_track(cards,total,tmp)
            cmd+=['-f','concat','-safe','0','-i','masks.ffconcat']
            graph=filters(W,H,ass_name)
        cmd += ["-filter_complex",graph,"-map","[vout]","-map","0:a?",
                "-c:v","libx264","-preset","veryfast","-crf","18","-fps_mode:v","passthrough",
                *(["-c:a","copy"] if meta["audio_codec"]=="aac" else ["-c:a","aac","-b:a","192k"]),"-movflags","+faststart",str(out)]
        if subprocess.run(cmd, cwd=tmp).returncode != 0:
            sys.exit("FFmpeg failed, see message above.")
        print("Done:", out)


if __name__ == "__main__":
    import os, sys
    if os.environ.get("SHEETCUT_GUI") != "1":
        sys.exit("Please start by running sheetcut_gui.py")
    main()
