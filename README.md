# SheetCut — AI-Driven Video Editor

**SheetCut** turns any video into a compact text **signal sheet** that an AI can read
like it watched the video. You paste the sheet into any AI, describe the edit you want,
and SheetCut renders the AI's **edit plan** into a finished MP4.

    video.mp4 ──► SheetCut Sheet ──► sheet.txt ──► AI ──► plan.json ──► SheetCut Render ──► final.mp4

All the heavy lifting is pure math + FFmpeg — no AI inside the tools, no internet needed.
The AI only makes the creative editing decisions; the renderer does the actual editing.

---

## How it works (3 steps)

### 1. Make the sheet
    python sheetcut_sheet.py VIDEO.mp4 [TRANSCRIPT.json] [--music SONG.mp3]

Produces `VIDEO_sheet.txt` (< ~195 KB) describing the video:
- **shots** — cut strength, camera move, steadiness, subject motion
- **look** — brightness, contrast, saturation, warmth, sharpness, texture, palette
- **geometry** — horizon line, tilt, vanishing point
- **subject** — face position, moving subject, image energy (for reframing)
- **audio** — loudness, spectrum, silence ranges, hits, tempo
- **speech** — transcript lines inside each shot, speaking speed
- **music** (optional) — a ≤10 KB `# MUSIC` block: loudness, tempo, sections, peak window, suggested volumes
- The exact **edit-plan JSON format** the AI must answer with is embedded in the header.

### 2. Ask an AI
Paste the sheet into any AI and tell it what you want, e.g.:
> "Make a 30-second vertical reel with captions, keep the best parts, add the song."

The AI replies with an **edit plan JSON** — save it as `plan.json`.
The plan format is defined once in `edit_common.py` and pasted into the sheet, so the AI
always knows what to write. Sloppy answers (seconds vs ms, markdown fences, missing keys)
are repaired with warnings, never crashes.

### 3. Render
    python sheetcut_render.py VIDEO.mp4 plan.json [--transcript T.json] [--music SONG.mp3]

Outputs `VIDEO_edit.mp4`.

---

## Features

**Editing**
- Exact cuts, speed (with pitch-safe audio), reorder clips
- Stabilise, denoise, horizon fix (auto-rotate from the sheet's tilt)
- Reframe to reel / square / landscape: crop follows the subject, black bars, or blurred background
- Animated punch-in zoom (focal point from the sheet)
- Colour grade (eq presets + custom), colour balance, sharpen, vignette
- Fades, dip-to-black, flash transitions
- **Captions** burned in from the transcript (pop / karaoke / classic / box styles, auto font)
- **Text titles / overlays** with fade in/out
- Audio clean-up, gain, mute, loudness normalisation
- **Background music** with auto-ducking under speech, start point, loop, fades and volume curve

**Music analysis (in the sheet)**
- Level, dynamic range, tone (centroid / flatness / bands)
- Tempo + beat grid
- Loudness profile, sections (quiet / mid / LOUD), beat-snapped section starts
- Loudest 10 s window (chorus / drop)
- Suggested volumes relative to the video's own loudness

**Robustness**
- Works on silent / black / blank videos, rotated phone videos, 1-second clips, multi-hour videos
- Auto frame sampling and auto shot merging to stay under the size cap
- Never crashes on a sloppy AI answer — repairs and warns

---

## Requirements

- **Python 3.9+**
- **FFmpeg** (`ffmpeg` + `ffprobe` on PATH — a full build with `libass` for captions)
- Python packages: `pip install opencv-python numpy`
- Optional: `face_detection_yunet*.onnx` next to the scripts for better face detection
  (otherwise OpenCV's built-in Haar cascade is used — no download needed)

---

## Files

| File | Job |
|---|---|
| `sheetcut_sheet.py` (was `video_signal_sheet.py`) | video → text signal sheet |
| `sheetcut_render.py` (was `render_edit_plan.py`) | video + plan → finished MP4 |
| `sheetcut_common.py` (was `edit_common.py`) | shared contract: probe, transcript, plan format |

Keep all three in the **same folder**.

---

## Quick start

    # 1. make the sheet
    python sheetcut_sheet.py video.mp4 transcript.json --music song.mp3

    # 2. paste sheet.txt into your AI, describe the edit, save the answer as plan.json

    # 3. render
    python sheetcut_render.py video.mp4 plan.json --transcript transcript.json --music song.mp3

No arguments = a file picker window opens (GUI mode).

Dry-run (check the plan, render nothing):

    python sheetcut_render.py video.mp4 plan.json --dry-run

---

## Notes & limits

- The sheet is **measurements, not meaning** — no object/scene/emotion understanding.
  The AI makes editing decisions from numbers (cuts, motion, faces, audio, speech).
- **Music is analysed (loudness/tempo/sections), not "heard"** — the AI picks sensible
  volume/ducking/fades from real numbers, but it can't judge musical taste or beat-match cuts.
- No LUTs, colour wheels, masks, speed ramps, or AI effects (inpainting, background removal).

---

## License

MIT 
