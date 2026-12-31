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

SIZES_WIDE, SIZES_TALL = (.27,.23,.19),(.36,.31,.26)
MAX_HEIGHT = .29
CAPTION_ZONE = .69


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


def look(video, t_s, total_s, size, detector, duration=2.0, capture=None):
    """-> (edge map, face boxes) from 3 frames while the card would be visible"""
    edges, faces = [], []
    for dt in (0, duration*.5, max(0,duration-.10)):
        at = max(0.0, min(t_s + dt, total_s - 0.08))
        frame=None
        if capture is not None and capture.isOpened() and capture.set(cv2.CAP_PROP_POS_MSEC,at*1000):
            ok,bgr=capture.read()
            if ok and abs(capture.get(cv2.CAP_PROP_POS_MSEC)-at*1000)<120:
                frame=cv2.resize(bgr,size,interpolation=cv2.INTER_AREA)
        if frame is None:
            cmd = ["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", str(video), "-frames:v", "1",
                   "-vf", f"scale={size[0]}:{size[1]}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
            res = subprocess.run(cmd, capture_output=True)
            if res.returncode == 0 and not res.stdout and edges:  # picture track ends before the file does
                print(f"note: no frame at {at:.2f}s (end of video), using the earlier frames.")
                continue
            if res.returncode != 0 or len(res.stdout) != size[0] * size[1] * 3:
                raise RuntimeError(f"Frame grab failed at {at:.3f}s: {res.stderr.decode(errors='replace').strip()}")
            frame = np.frombuffer(res.stdout, np.uint8).reshape(size[1], size[0], 3)
        edges.append(cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 60, 160) / 255.0)
        detector.setInputSize(size)
        found = detector.detect(frame)[1]
        for f in (found if found is not None else []):
            x, y, w, h = f[:4]
            faces.append((x - 0.25 * w, y - 0.35 * h, x + 1.25 * w, y + 1.3 * h))  # hair, chin, margin
    return np.mean(edges, axis=0), faces


def place(busy,faces,img_w,img_h,last):
    """Find a side inset within the upper 69 percent, avoiding all sampled faces."""
    H,W=busy.shape
    options=[]
    for step,ratio in enumerate(SIZES_TALL if H>W else SIZES_WIDE):
        scale=min(W*ratio/img_w,H*MAX_HEIGHT/img_h)
        w,h=max(2,round(img_w*scale)),max(2,round(img_h*scale))
        margin=max(3,round(.035*W))
        for side,x in [('left',margin),('right',W-w-margin)]:
            for frac in (.1,.24,.39,.52):
                y=round(frac*H)
                if y+h>CAPTION_ZONE*H:continue
                if any(x<r and x+w>l and y<b and y+h>t for l,t,r,b in faces):continue
                cost=float(np.mean(busy[y:y+h,x:x+w]))+.027*step+.022*(last==side)+.03*abs(frac-.24)
                options.append((cost,side,x,y,w,h))
    return min(options) if options else None


def make_card(src,width,height,border,out):
    border=max(1,min(border,width//6,height//6))
    with Image.open(src) as im:
        pic=ImageOps.exif_transpose(im).convert('RGB')
        pic.thumbnail((max(1,width-2*border),max(1,height-2*border)),getattr(Image,"Resampling",Image).LANCZOS)
        card=ImageOps.expand(pic,border,fill=(246,246,246))
        card.save(out)
    return card.size


def overlay_track(cards,W,H,total,tmp):
    """A single timed transparent PNG stream avoids a decoder per image."""
    root=Path(tmp)
    blank=Image.new('RGBA',(W,H),(0,0,0,0))
    blank.save(root/'blank.png')
    cues={0:'blank.png',total:'blank.png'}
    for index,c in enumerate(cards):
        png=f'side_{index}.png'
        sheet=blank.copy()
        with Image.open(c['png']) as card:sheet.paste(card,(c['x'],c['y']))
        sheet.save(root/png,compress_level=1)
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
    args = ap.parse_args()

    video, tpath, folder = args.video, args.transcript, args.folder or FOLDER
    ass_picked = args.ass or args.timing_ass
    if not video:
        video, ass_picked, folder = pick()
        if not (video and folder):
            sys.exit("Cancelled.")
    video, folder = Path(video).resolve(), Path(folder)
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

    if tpath:
        from speech28 import prepare
        transcript=prepare(transcript,video,meta["has_audio"])
    picks, wanted = match(transcript, total, folder)
    aw = max(64,round(480*W/max(W,H)))
    size = (aw, int(round(H * aw / W / 2)) * 2)
    k = W / aw  # analysis pixels -> video pixels
    detector = face_detector()
    border = max(3, int(0.006 * min(W, H)))

    with tempfile.TemporaryDirectory() as tmp:
        cards, last = [], None
        capture=cv2.VideoCapture(str(video))
        try:
            for p in picks:
                src = folder / p["file"]
                if not src.exists():
                    raise FileNotFoundError(f"Image listed in the index is missing: {src}")
                try:
                    with Image.open(src) as im:
                        iw, ih = ImageOps.exif_transpose(im).size
                except (OSError,ValueError):
                    print("Skipping unreadable image",src.name)
                    continue
                busy, faces = look(video, p["t"] / 1000, total / 1000, size, detector,p["duration_ms"]/1000,capture)
                spot = place(busy, faces, iw, ih, last)
                if not spot:
                    print(f"{fmt_clock(p['t']):>7}  {p['word']:<14} skipped: no space without covering a face")
                    continue
                _, name, x, y, cw, ch = spot
                last = name
                png = Path(tmp) / f"card_{len(cards)}.png"
                make_card(src, int(cw * k), int(ch * k), border, png)
                cards.append(dict(png=png,start=p["t"],end=p["t"]+p["duration_ms"],
                                  x=int(x*k),y=int(y*k),pos=name))
                print(f"{fmt_clock(p['t']):>7}  {p['word']:<14} {p['file']}  {name}")
        finally:
            capture.release()
        print(f"\nWanted {wanted}, placed {len(cards)}.")
        if args.preview or not cards:
            return

        out = video.with_name(video.stem + "_images.mp4")
        n = 2
        while out.exists():
            out = video.with_name(f"{video.stem}_images_{n}.mp4")
            n += 1
        cmd = ["ffmpeg", "-y", "-v", "error", "-stats", "-i", str(video)]
        overlay_track(cards,W,H,total,tmp)
        cmd+=["-f","concat","-safe","0","-i","cards.ffconcat"]
        ass_src = Path(ass_picked) if ass_picked else None
        ass_name = None
        if args.ass and ass_src and ass_src.exists():
            ass_name = "captions.ass"
            (Path(tmp) / ass_name).write_bytes(ass_src.read_bytes())
            print(f"Captions on top: {ass_src.name}")
        cmd += ["-filter_complex",build_filter(ass_name),"-map","[vout]","-map","0:a?",
                "-c:v","libx264","-preset","fast","-crf","18","-fps_mode:v","passthrough",
                "-c:a","aac","-b:a","192k","-movflags","+faststart",str(out)]
        if subprocess.run(cmd, cwd=tmp).returncode != 0:
            sys.exit("FFmpeg failed, see message above.")
        print("Done:", out)


if __name__ == "__main__":
    import os, sys
    if os.environ.get("SHEETCUT_GUI") != "1":
        sys.exit("Please start by running sheetcut_gui.py")
    main()
