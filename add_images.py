"""Adds supporting image cards to a finished (or any) video. No AI.

  python add_images.py                 (pickers: video, transcript, images folder)
  python add_images.py --preview       (only show time / word / image / position)

Needs: edit_common.py, image_matcher.py and face_detection_yunet*.onnx in the same folder.
"""
import argparse, random, re, subprocess, sys, tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from edit_common import fmt_clock, load_transcript, probe_video
from image_matcher import FOLDER, match

SIZES_WIDE, SIZES_TALL = (0.48, 0.42, 0.36), (0.62, 0.54, 0.46)  # card width / video width
MAX_HEIGHT = 0.52      # card height / video height
CAPTION_ZONE = 0.74    # nothing goes below this (captions live there)
FADE_S = 0.10
LEAD_MS = 100


def _ass_ms(ts):
    h, m, s = ts.strip().split(":")
    sec, cs = (s.split(".") + ["0"])[:2]
    return ((int(h) * 60 + int(m)) * 60 + int(sec)) * 1000 + int(cs.ljust(2, "0")[:2]) * 10


def load_ass_transcript(ass_path):
    """Parse Dialogue lines from an .ass file into transcript segments for image_matcher."""
    out = []
    for line in Path(ass_path).read_text(encoding="utf-8-sig", errors="replace").splitlines():
        if not line.startswith("Dialogue:"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10:
            continue
        style = parts[3].strip()
        if style and style != "Cap":
            continue
        s, e = _ass_ms(parts[1]), _ass_ms(parts[2])
        txt = re.sub(r"\{[^}]*\}", "", parts[9])
        txt = txt.replace("\\N", " ").replace("\\n", " ").strip()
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


def look(video, t_s, total_s, size, detector):
    """-> (edge map, face boxes) from 3 frames while the card would be visible"""
    edges, faces = [], []
    for dt in (0.2, 1.1, 2.0):
        at = max(0.0, min(t_s + dt, total_s - 0.15))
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


def place(busy, faces, img_w, img_h, last):
    H, W = busy.shape
    return (0.0, "full", 0, 0, W, H)


def make_card(src, width, height, border, out):
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        card = ImageOps.fit(im, (max(2, width), max(2, height)), Image.LANCZOS)
    card.save(out)
    return card.size


def build_filter(cards, W, ass_name=None):
    chains, last = [], "[0:v]"
    for i, c in enumerate(cards, 1):
        t0, t1, d = c["t0"], c["t0"] + c["dur"], c["dur"]
        x, y = str(c["x"]), str(c["y"])
        slide = f"max(0,1-(t-{t0:.3f})/{FADE_S})"
        if "left" in c["pos"]:
            x = f"'{x}-{int(0.08 * W)}*{slide}'"
        elif "right" in c["pos"]:
            x = f"'{x}+{int(0.08 * W)}*{slide}'"
        elif c["pos"] != "full":
            y = f"'{y}-{int(0.05 * W)}*{slide}'"
        chains.append(f"[{i}:v]format=rgba,fade=t=in:st=0:d={FADE_S}:alpha=1,"
                      f"fade=t=out:st={d - FADE_S:.3f}:d={FADE_S}:alpha=1,setpts=PTS+{t0:.3f}/TB[c{i}]")
        chains.append(f"{last}[c{i}]overlay=x={x}:y={y}:eof_action=pass:enable='between(t,{t0:.3f},{t1:.3f})'[v{i}]")
        last = f"[v{i}]"
    sub = f",subtitles=filename={ass_name}" if ass_name else ""
    chains.append(f"{last}scale=trunc(iw/2)*2:trunc(ih/2)*2{sub},format=yuv420p[vout]")
    return ";".join(chains)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("transcript", nargs="?")
    ap.add_argument("--folder", default=None)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--ass", default=None)
    args = ap.parse_args()

    video, tpath, folder = args.video, args.transcript, args.folder or FOLDER
    ass_picked = args.ass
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

    picks, wanted = match(transcript, total, folder)
    aw = 480
    size = (aw, int(round(H * aw / W / 2)) * 2)
    k = W / aw  # analysis pixels -> video pixels
    detector = face_detector()
    border = max(3, int(0.006 * min(W, H)))

    with tempfile.TemporaryDirectory() as tmp:
        cards, last = [], None
        for p in picks:
            src = folder / p["file"]
            if not src.exists():
                raise FileNotFoundError(f"Image listed in the index is missing: {src}")
            with Image.open(src) as im:
                iw, ih = ImageOps.exif_transpose(im).size
            busy, faces = look(video, p["t"] / 1000, total / 1000, size, detector)
            spot = place(busy, faces, iw, ih, last)
            if not spot:
                print(f"{fmt_clock(p['t']):>7}  {p['word']:<14} skipped: no space without covering a face")
                continue
            _, name, x, y, cw, ch = spot
            last = name
            png = Path(tmp) / f"card_{len(cards)}.png"
            make_card(src, int(cw * k), int(ch * k), border, png)
            cards.append({"png": png, "t0": max(0.0, (p["t"] - LEAD_MS) / 1000), "dur": p["duration_ms"] / 1000,
                          "x": int(x * k), "y": int(y * k), "pos": name})
            print(f"{fmt_clock(p['t']):>7}  {p['word']:<14} {p['file']}  {name}")
        print(f"\nWanted {wanted}, placed {len(cards)}.")
        if args.preview or not cards:
            return

        out = video.with_name(video.stem + "_images.mp4")
        n = 2
        while out.exists():
            out = video.with_name(f"{video.stem}_images_{n}.mp4")
            n += 1
        cmd = ["ffmpeg", "-y", "-v", "error", "-stats", "-i", str(video)]
        for c in cards:
            cmd += ['-loop', '1', '-framerate', f"{meta['fps']:.3f}", '-t', f"{c['dur']:.3f}", '-i', c['png'].name]
        ass_src = Path(ass_picked) if ass_picked else None
        ass_name = None
        if args.ass and ass_src and ass_src.exists():
            ass_name = "captions.ass"
            (Path(tmp) / ass_name).write_bytes(ass_src.read_bytes())
            print(f"Captions on top: {ass_src.name}")
        cmd += ["-filter_complex", build_filter(cards, W, ass_name), "-map", "[vout]", "-map", "0:a?",
                "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", str(out)]
        if '-filter_complex' in cmd:
            _i = cmd.index('-filter_complex'); _fc = Path(tmp) / '_fc_script.txt'; _fc.write_text(cmd[_i+1], encoding='utf-8'); cmd[_i:_i+2] = ['-/filter_complex', '_fc_script.txt']
        if subprocess.run(cmd, cwd=tmp).returncode != 0:
            sys.exit("FFmpeg failed, see message above.")
        print("Done:", out)


if __name__ == "__main__":
    import os, sys
    if os.environ.get("SHEETCUT_GUI") != "1":
        sys.exit("Please start by running sheetcut_gui.py")
    main()
