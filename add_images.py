"""Adds supporting image cards to a finished (or any) video. No AI.

  python add_images.py                 (pickers: video, transcript, images folder)
  python add_images.py --preview       (only show time / word / image / position)

Needs: edit_common.py, image_matcher.py and face_detection_yunet*.onnx in the same folder.
"""
import argparse, subprocess, sys, tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from edit_common import fmt_clock, load_transcript, probe_video
from image_matcher import FOLDER, match

SIZES_WIDE, SIZES_TALL = (0.48, 0.42, 0.36), (0.62, 0.54, 0.46)  # card width / video width
MAX_HEIGHT = 0.52      # card height / video height
CAPTION_ZONE = 0.74    # nothing goes below this (captions live there)
FADE_S = 0.25


def pick():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    v = filedialog.askopenfilename(title="Select the video", filetypes=[("Video", "*.mp4 *.mkv *.mov *.webm *.avi *.m4v")])
    t = v and filedialog.askopenfilename(title="Select the transcript OF THIS VIDEO", filetypes=[("Transcript", "*.json *.jsonl *.srt *.vtt")])
    f = t and filedialog.askdirectory(title="Select the images folder", initialdir=FOLDER)
    return v, t, f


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
    """-> (score, name, x, y, card_w, card_h) in analysis-frame pixels, or None"""
    H, W = busy.shape
    margin = int(0.04 * min(W, H))
    best = None
    for rank, frac in enumerate(SIZES_TALL if H > W else SIZES_WIDE):
        scale = min(frac * W / img_w, MAX_HEIGHT * H / img_h)
        cw, ch = int(img_w * scale), int(img_h * scale)
        left, mid, right = margin, (W - cw) // 2, W - cw - margin
        top, centre, low = margin, max(margin, int(0.45 * H - ch / 2)), int(CAPTION_ZONE * H) - ch
        spots = {"top-right": (right, top), "top-left": (left, top), "top": (mid, top),
                 "right": (right, centre), "left": (left, centre), "low-right": (right, low), "low-left": (left, low)}
        for name, (x, y) in spots.items():
            if y < 0 or y + ch > CAPTION_ZONE * H + 1:
                continue
            score = float(busy[y:y + ch, x:x + cw].mean())
            score += 0.02 * rank + (0.025 if name == last else 0) + (0.015 if name.startswith("low") else 0)
            if best is None or score < best[0]:
                best = (score, name, x, y, cw, ch)
    return best


def make_card(src, width, height, border, out):
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = im.resize((max(2, width - 2 * border), max(2, height - 2 * border)), Image.LANCZOS)
    card = ImageOps.expand(im, border=border, fill="white")
    card.save(out)
    return card.size


def build_filter(cards, W):
    chains, last = [], "[0:v]"
    for i, c in enumerate(cards, 1):
        t0, t1, d = c["t0"], c["t0"] + c["dur"], c["dur"]
        x, y = str(c["x"]), str(c["y"])
        slide = f"max(0,1-(t-{t0:.3f})/{FADE_S})"
        if "left" in c["pos"]:
            x = f"'{x}-{int(0.08 * W)}*{slide}'"
        elif "right" in c["pos"]:
            x = f"'{x}+{int(0.08 * W)}*{slide}'"
        else:
            y = f"'{y}-{int(0.05 * W)}*{slide}'"
        chains.append(f"[{i}:v]format=rgba,fade=t=in:st=0:d={FADE_S}:alpha=1,"
                      f"fade=t=out:st={d - FADE_S:.3f}:d={FADE_S}:alpha=1,setpts=PTS+{t0:.3f}/TB[c{i}]")
        chains.append(f"{last}[c{i}]overlay=x={x}:y={y}:eof_action=pass:enable='between(t,{t0:.3f},{t1:.3f})'[v{i}]")
        last = f"[v{i}]"
    chains.append(f"{last}scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p[vout]")
    return ";".join(chains)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", nargs="?")
    ap.add_argument("transcript", nargs="?")
    ap.add_argument("--folder", default=None)
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    video, tpath, folder = args.video, args.transcript, args.folder or FOLDER
    if not (video and tpath):
        video, tpath, folder = pick()
        if not (video and tpath and folder):
            sys.exit("Cancelled.")
    video, folder = Path(video).resolve(), Path(folder)
    meta = probe_video(video)
    W, H, total = meta["width"], meta["height"], meta["duration_ms"]
    transcript = load_transcript(tpath, total)
    if max(s["e"] for s in transcript) > total + 3000:
        print("WARNING: transcript is longer than the video. Is it the transcript of THIS video?")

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
            cards.append({"png": png, "t0": p["t"] / 1000, "dur": p["duration_ms"] / 1000,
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
            cmd += ["-loop", "1", "-framerate", f"{meta['fps']:.3f}", "-t", f"{c['dur']:.3f}", "-i", str(c["png"])]
        cmd += ["-filter_complex", build_filter(cards, W), "-map", "[vout]", "-map", "0:a?",
                "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", str(out)]
        if subprocess.run(cmd).returncode != 0:
            sys.exit("FFmpeg failed, see message above.")
        print("Done:", out)


if __name__ == "__main__":
    main()
