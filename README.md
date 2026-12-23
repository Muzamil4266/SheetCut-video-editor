# SheetCut Video Editor

**SheetCut** is an AI-assisted, signal-driven video editing pipeline and desktop wizard. It analyzes any video into a compact text **signal sheet** (capturing shot boundaries, camera motion, texture, geometry, face presence, audio loudness/tempo, and optional transcript), lets an AI generate a structured JSON edit plan (`penny-edit-plan/1`), and renders the final MP4 with reframing, color grading, speed changes, transitions, scored background music, face-aware supporting image cards, and `.ass` captions.

## Features

* **Signal Sheet Generation (`video_signal_sheet.py`)**
  * Converts any video into a compact text signal sheet (auto-fitted under `--max-chars`, default `100,000` chars) so an AI can "read" the entire video.
  * Analyzes visual shots (cut strength, camera motion, zoom, tilt, sharpness, blur, brightness/fade trends), keyframe geometry/layout/texture/color palette, and faces via YuNet ONNX.
  * Runs on-screen text detection (`pp-ocrv6_tiny_det.onnx`) and scene tagging (`mobilenetv3_small.onnx` + `imagenet_classes.txt`) once per shot keyframe.
  * Scans audio for loudness (`dB`), silence ranges, onset hits, spectral balance, and tempo (BPM & beat grid).
  * Supports optional transcripts (`.json`, `.jsonl`, `.srt`, `.vtt`) and aligns speech runs to shots.
* **Edit Plan Rendering (`render_edit_plan.py`)**
  * Consumes the original video and an AI-generated edit-plan JSON (`penny-edit-plan/1` schema, also handles wrapped JSON/markdown chatter).
  * Applies clip trimming, speed scaling (`atempo` + `setpts`), reframing (`crop`, `fit`, `blur_pad`), dynamic zoom/pan, rotation, stabilization, video denoising, sharpening, vignette, and color grading presets/custom `eq` + `colorbalance`.
  * Builds a full-timeline **scored background music bed** with segment mapping, looping, crossfades, and volume curves.
  * Exports re-timed `.transcript.json` and supports `.ass` caption/overlay generation (including Hindi/Devanagari font fallback via `Nirmala UI`).
* **Face-Aware Supporting Image Cards (`add_images.py` & `image_matcher.py`)**
  * Matches transcript or `.ass` dialogue words against a local image index (`image_index_clean.json`) using exact matches, stand-ins, and WordNet hypernym parents.
  * Inspects 3 video frames per card using edge density (Canny) and YuNet face detection to place cards without covering faces.
  * Renders smooth slide-in/fade-out RGBA overlays onto the video.
* **Desktop GUI Wizard (`sheetcut_gui.py`)**
  * A dark-themed CustomTkinter wizard that wraps the entire workflow:
    1. Options (Music / Captions / Supporting Images toggles)
    2. Pick Video & Paste Transcript (or paste an existing signal sheet)
    3. Review & Copy Signal Sheet
    4. Paste AI Edit Plan JSON
    5. Pick Background Music *(optional)*
    6. Render Video (or pick an already rendered video)
    7. Add Supporting Images *(optional)*
    8. Apply `.ass` Captions *(optional)*
    9. Done (Open Output Folder / Start Over)
* **Shared Contract (`edit_common.py`)**
  * Provides rotation-aware `ffprobe` wrappers (`probe_video`, `probe_audio`), transcript loading/unit detection, JSON extraction, plan normalization (`normalize_plan`), and music segment timeline mapping (`resolve_music_segments`).

## Project Structure

| File | Lines | Purpose |
| :--- | :--- | :--- |
| `edit_common.py` | 780 | Shared contract: probing, transcript parsing, JSON extraction, edit-plan schema (`penny-edit-plan/1`) normalization, music mapping |
| `video_signal_sheet.py` | 1732 | Video/audio/transcript analyzer that outputs a compact AI-readable signal sheet |
| `render_edit_plan.py` | 770 | FFmpeg-based renderer: video + edit-plan JSON (+ optional music/transcript) → MP4 |
| `image_matcher.py` | 214 | Transcript-to-image matcher using `image_index_clean.json` and NLTK WordNet |
| `add_images.py` | 221 | Places matched supporting image cards onto a video while avoiding faces |
| `sheetcut_gui.py` | 1054 | CustomTkinter GUI wizard orchestrating the full pipeline |

## Requirements

### System Dependencies

* **Python 3.9+**
* **FFmpeg & FFprobe** installed and available on your system `PATH`

### Python Packages

```bash
pip install opencv-python numpy onnxruntime pillow customtkinter nltk
```

*(For `image_matcher.py` / `add_images.py`, ensure NLTK WordNet data is downloaded:)*

```bash
python -c "import nltk; nltk.download('wordnet')"
```

### Model & Asset Files

Place these files in the project root directory (strictly checked at startup by `video_signal_sheet.py` and `add_images.py`):

* `pp-ocrv6_tiny_det.onnx` (on-screen text detection)
* `mobilenetv3_small.onnx` (scene tagging)
* `imagenet_classes.txt` (labels for `mobilenetv3_small.onnx`)
* `face_detection_yunet*.onnx` (e.g., `face_detection_yunet_2023mar.onnx` for YuNet face detection)
* **Supporting Images Folder** *(optional, for `add_images.py`)*: defaults to `Supporting-images/` containing `image_index_clean.json` (and optional `blocked.txt` with one excluded filename per line).

## Usage

### 1. GUI Wizard (Recommended)

```bash
python sheetcut_gui.py
```

Follow the step-by-step wizard to generate the signal sheet, paste the AI's edit plan JSON, optionally add music/images/captions, and render the final video.

### 2. Command Line Workflow

#### Step 1: Generate the Signal Sheet

```bash
python video_signal_sheet.py input.mp4 [transcript.json] --out sheet.txt
```

If no video path is provided, a file picker dialog will open.

**Options:**

* `--sample-fps`: Frame sampling rate (`0` = automatic, up to 4 fps for short clips, min 0.4 fps)
* `--threshold`: Scene-cut strength `0..1` (default: `0.36`)
* `--min-shot`: Minimum shot length in seconds (default: `1.0`)
* `--max-shot`: Split long shots every `N` seconds (`0` = never, default: `20.0`)
* `--min-silence-ms`: Minimum silence duration (`0` = automatic: `350` ms, or `500` ms for videos > 1 hour)
* `--transcript-unit`: `auto` | `ms` | `s`
* `--max-chars`: Hard ceiling for sheet size (default: `100000`)
* `--out`: Output `.txt` path (default: `<video_stem>_sheet.txt`)
* `--save-json`: Also export raw metadata and shot boundaries as `.json`

Paste the generated `.txt` file into your AI and ask it to return an edit plan JSON.

#### Step 2: Render the Edit Plan

```bash
python render_edit_plan.py input.mp4 editplan.json --music track.mp3 --transcript transcript.json --out output.mp4
```

**Options:**

* `--transcript`: Transcript file (`.json`, `.jsonl`, `.srt`, `.vtt`)
* `--music`: Background music file (`.mp3`, `.wav`, `.m4a`, `.aac`, `.ogg`, `.flac`)
* `--out`: Output `.mp4` path
* `--dry-run`: Validate the plan and print the clip table without rendering
* `--keep-temp`: Keep intermediate clip/music temp files
* `--tmp`: Custom directory for temporary render files

#### Step 3: Match & Add Supporting Image Cards *(Optional)*

Preview matched images for a transcript:

```bash
python image_matcher.py transcript.json --folder Supporting-images
```

Overlay image cards onto the rendered video (avoiding faces):

```bash
python add_images.py output.mp4 [transcript.json] --ass captions.ass --folder Supporting-images --preview
```

**Options:**

* `--folder`: Path to the supporting images folder containing `image_index_clean.json`
* `--ass`: `.ass` subtitle file (used to derive dialogue segments if no transcript is passed, and optionally burned in)
* `--preview`: Preview mode

## License

No license file was detected in this repository. Add a `LICENSE` file if you plan to distribute this project.
