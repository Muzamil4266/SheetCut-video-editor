"""
edit_common.py  -  the ONE shared contract between
    video_signal_sheet.py  (video -> text sheet)   and
    render_edit_plan.py    (video + edit plan JSON -> mp4).

Keep the three files in the same folder. Why this file exists: the old two programs each had their own idea of
time units, field names, rotation, transcript format and plan format, so every AI answer broke one of them.
Now both programs call the same code for:
  * probing a video (duration, rotation-aware size, fps, audio)
  * reading the transcript JSON / JSONL / SRT written by the Penny Notes transcriber (or Whisper)
  * the edit-plan format (PLAN_SPEC_TEXT is pasted into the sheet header, normalize_plan() reads the AI's answer)

All times everywhere are INTEGER MILLISECONDS of the ORIGINAL video.
"""
import json
import math
import re
import subprocess
from pathlib import Path

SCHEMA = "penny-edit-plan/1"

# ----------------------------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------------------------


def fmt_clock(ms, tenth=True):
    t = max(0.0, float(ms) / 1000.0)
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    if h > 0:
        return f"{h}:{m:02d}:{s:04.1f}" if tenth else f"{h}:{m:02d}:{int(s):02d}"
    return f"{m}:{s:04.1f}" if tenth else f"{m}:{int(s):02d}"


def _num(v, default=None):
    try:
        if isinstance(v, bool):
            return default
        x = float(v)
        if math.isnan(x) or math.isinf(x):
            return default
        return x
    except (TypeError, ValueError):
        return default


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _frac(txt):
    """'30000/1001' -> 29.97 ; '0/0' -> 0"""
    try:
        s = str(txt)
        if "/" in s:
            a, b = s.split("/", 1)
            b = float(b)
            return float(a) / b if b else 0.0
        return float(s)
    except Exception:
        return 0.0


# ----------------------------------------------------------------------------------------------------------------
# ffprobe
# ----------------------------------------------------------------------------------------------------------------


def probe_video(path):
    """Rotation-aware probe. width/height are the DISPLAY size (what a player shows and what ffmpeg decodes to)."""
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError:
        raise RuntimeError("ffprobe / ffmpeg not found. Install FFmpeg and add its 'bin' folder to PATH.")
    if res.returncode != 0:
        raise RuntimeError("ffprobe could not read this file:\n" + res.stderr.strip()[-800:])
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    v = next((s for s in streams if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")), None)
    if v is None:
        v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise RuntimeError("No video stream in this file.")
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)

    w = int(v.get("width") or 0)
    h = int(v.get("height") or 0)
    rot = 0
    try:
        rot = int(round(float((v.get("tags") or {}).get("rotate", 0))))
    except Exception:
        rot = 0
    for sd in v.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                rot = int(round(float(sd["rotation"])))
            except Exception:
                pass
    rot = rot % 360
    if rot in (90, 270):
        w, h = h, w

    fps = _frac(v.get("avg_frame_rate")) or _frac(v.get("r_frame_rate")) or 25.0
    if fps <= 0 or fps > 240:
        fps = 25.0

    dur = _num(fmt.get("duration"), 0.0) or _num(v.get("duration"), 0.0) or 0.0
    if dur <= 0:
        nb = _num(v.get("nb_frames"), 0.0) or 0.0
        if nb > 0:
            dur = nb / fps
    if dur <= 0 and a is not None:
        dur = _num(a.get("duration"), 0.0) or 0.0
    return {
        "duration_ms": int(round(dur * 1000)),
        "duration_s": float(dur),
        "width": w,
        "height": h,
        "rotation": rot,
        "fps": float(fps),
        "codec": v.get("codec_name", "?"),
        "pix_fmt": v.get("pix_fmt", "?"),
        "has_audio": a is not None,
        "audio_codec": (a or {}).get("codec_name", ""),
        "audio_rate": int(_num((a or {}).get("sample_rate"), 0) or 0),
        "size_bytes": int(_num(fmt.get("size"), 0) or 0),
        "bit_rate": int(_num(fmt.get("bit_rate"), 0) or 0),
    }


def probe_audio(path):
    """Probe a music / audio file (no video stream needed). -> {duration_ms, codec, sample_rate, title, artist}"""
    cmd = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    except FileNotFoundError:
        raise RuntimeError("ffprobe / ffmpeg not found. Install FFmpeg and add its 'bin' folder to PATH.")
    if res.returncode != 0:
        raise RuntimeError("ffprobe could not read the music file:\n" + res.stderr.strip()[-500:])
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    a = next((x for x in streams if x.get("codec_type") == "audio"), None)
    if a is None:
        raise RuntimeError("No audio stream in the music file.")
    dur = _num(fmt.get("duration"), 0.0) or _num(a.get("duration"), 0.0) or 0.0
    tags = {str(k).lower(): str(v) for k, v in (fmt.get("tags") or {}).items()}
    return {
        "duration_ms": int(round(dur * 1000)),
        "codec": a.get("codec_name", "?"),
        "sample_rate": int(_num(a.get("sample_rate"), 0) or 0),
        "title": tags.get("title", "")[:60],
        "artist": tags.get("artist", "")[:60],
    }


# ----------------------------------------------------------------------------------------------------------------
# transcript (Penny Notes transcriber JSON / JSONL, Whisper JSON, SRT, VTT)
# ----------------------------------------------------------------------------------------------------------------

_START_KEYS = ("start_ms", "startMs", "start", "from", "t0", "begin", "source_start", "in")
_END_KEYS = ("end_ms", "endMs", "end", "to", "t1", "source_end", "out")
_TEXT_KEYS = ("text", "word", "caption", "sentence", "content", "transcript")
_LIST_KEYS = ("segments", "selected_clips", "clips", "transcript", "results", "items", "utterances", "chunks", "words")


def _first(o, keys):
    for k in keys:
        if k in o and o[k] is not None:
            return k, o[k]
    return None, None


def detect_unit(values, duration_ms, ints_only, hint=None, plan=False):
    """'ms' or 's'. Penny Notes writes integer ms, Whisper writes float seconds."""
    if hint in ("ms", "s"):
        return hint
    vals = [v for v in values if v is not None]
    if not vals:
        return "ms"
    mx = max(vals)
    dur_s = duration_ms / 1000.0 if duration_ms else 0.0
    if dur_s > 0:
        if mx > dur_s * 1.5:
            return "ms"  # bigger than the whole video counted in seconds -> must be ms
        if plan and dur_s >= 5 and mx <= 1000:
            return "s"  # a plan whose every time is inside the first second (in ms) is really seconds
        return "ms" if ints_only else "s"
    return "ms" if (ints_only or mx > 7200) else "s"


def _collect_items(data):
    """-> list of raw dicts from any of the known layouts"""
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        for k in _LIST_KEYS:
            if isinstance(data.get(k), list):
                return [x for x in data[k] if isinstance(x, dict)]
    return []


_SRT_T = re.compile(r"(\d+):(\d{2}):(\d{2})[.,](\d{1,3})\s*-->\s*(\d+):(\d{2}):(\d{2})[.,](\d{1,3})")


def _parse_srt(raw):
    out = []
    blocks = re.split(r"\n\s*\n", raw.replace("\r\n", "\n"))
    for b in blocks:
        lines = [l for l in b.split("\n") if l.strip()]
        for i, l in enumerate(lines):
            m = _SRT_T.search(l)
            if m:
                g = m.groups()
                s = (int(g[0]) * 3600 + int(g[1]) * 60 + int(g[2])) * 1000 + int(g[3].ljust(3, "0"))
                e = (int(g[4]) * 3600 + int(g[5]) * 60 + int(g[6])) * 1000 + int(g[7].ljust(3, "0"))
                txt = " ".join(x.strip() for x in lines[i + 1:] if not x.strip().isdigit()).strip()
                txt = re.sub(r"<[^>]+>", "", txt)
                if txt:
                    out.append({"s": s, "e": e, "text": txt})
                break
    return out


def load_transcript(path, duration_ms=0, unit="auto"):
    """-> sorted list of {"s": ms, "e": ms, "text": str, "words": [{"s","e","w"}]?}.  Returns [] only when no path is given; raises FileNotFoundError / ValueError on a bad file."""
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Transcript not found: {p}")
    raw = p.read_text(encoding="utf-8-sig", errors="replace").strip()
    if not raw:
        raise ValueError(f"Transcript file is empty: {p}")
    suf = p.suffix.lower()
    if suf in (".srt", ".vtt"):
        sr = sorted(_parse_srt(raw), key=lambda x: x["s"])
        if not sr: raise ValueError(f"Transcript SRT/VTT has no valid entries: {p}")
        return sr

    objs = []
    if suf == ".jsonl":
        for ln, line in enumerate(raw.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Transcript line {ln} is not valid JSON ({e}): {p}") from e
            if not isinstance(o, dict):
                raise ValueError(f"Transcript line {ln} is not a JSON object: {p}")
            objs.append(o)
    else:
        i = min([x for x in (raw.find("["), raw.find("{")) if x != -1] or [0])
        try:
            objs = _collect_items(json.loads(raw[i:]))
        except json.JSONDecodeError as e:
            raise ValueError(f"Transcript is not valid JSON ({e}): {p}") from e

    rows, starts, ends, ints_only, hint = [], [], [], True, None
    for o in objs:
        ks, sv = _first(o, _START_KEYS)
        ke, ev = _first(o, _END_KEYS)
        _, tv = _first(o, _TEXT_KEYS)
        s = _num(sv)
        e = _num(ev, s)
        txt = str(tv or "").strip()
        if s is None or not txt:
            continue
        if ks in ("start_ms", "startMs"):
            hint = "ms"
        if isinstance(sv, float) and sv != int(sv):
            ints_only = False
        rows.append((s, e if e is not None else s, txt, o))
        starts.append(s)
        ends.append(e if e is not None else s)
    if not rows:
        raise ValueError(f"Transcript has no valid timestamped entries: {p}")
    u = detect_unit(starts + ends, duration_ms, ints_only, hint if unit == "auto" else unit)
    k = 1000.0 if u == "s" else 1.0
    out = []
    for s, e, txt, o in rows:
        s_ms, e_ms = int(round(s * k)), int(round(e * k))
        if e_ms < s_ms:
            e_ms = s_ms
        item = {"s": s_ms, "e": e_ms, "text": txt}
        ws = o.get("words")
        if isinstance(ws, list):
            wl = []
            for w in ws:
                if not isinstance(w, dict):
                    continue
                wks, wsv = _first(w, _START_KEYS)
                wke, wev = _first(w, _END_KEYS)
                ws_, we_ = _num(wsv), _num(wev)
                wt = str(w.get("word") or w.get("text") or "").strip()
                if ws_ is not None and we_ is not None and wt:
                    ks_ = 1.0 if wks in ("start_ms", "startMs") else k  # *_ms keys are always ms
                    ke_ = 1.0 if wke in ("end_ms", "endMs") else k
                    wl.append({"s": int(round(ws_ * ks_)), "e": int(round(we_ * ke_)), "w": wt})
            if ws and not wl:
                raise ValueError(f"Transcript has 'words' but none has a readable start, end and word: {p}")
            if wl:
                item["words"] = wl
        out.append(item)
    out.sort(key=lambda x: x["s"])
    return out


# ----------------------------------------------------------------------------------------------------------------
# edit plan: what the AI must write (PLAN_SPEC_TEXT) and how the renderer reads it (normalize_plan)
# ----------------------------------------------------------------------------------------------------------------

PLAN_SPEC_TEXT = """\
# HOW TO ANSWER (for the AI that reads this sheet)
You are the video editor. Read the sheet, follow the user's wishes, answer with ONE JSON object and nothing else
(no markdown fence, no comments). All times are INTEGER MILLISECONDS of the ORIGINAL video, taken from the sheet.
Clips play in the order you list them (you may reorder, e.g. hook first). Never invent times outside 0..duration.
Cut on silence gaps (SIL lines) and speech boundaries (T lines / PAUSE list), not in the middle of a word.
{
 "schema": "penny-edit-plan/1",
 "global": {                        // every key optional
  "resolution": "source",           // "source" | "reel" (1080x1920) | "landscape" (1920x1080) | "square" (1080x1080) | "WxH"
  "fit": "crop",                    // how a different aspect is filled: "crop" (follows subject) | "fit" (black bars) | "blur_pad" (blurred background)
  "fps": "source", "crf": 18,       // crf 14-23, lower = better quality
  "color_grade": "cinematic",       // vivid|warm|cool|cinematic|pop|bw  or {"brightness":0.02,"contrast":1.1,"saturation":1.1,"gamma":1.0}
  "audio_cleanup": true, "normalize_audio_lufs": -14,
  "fade_out_end_ms": 800,
  "captions": {"enabled": true, "style": "pop", "position": "bottom", "max_words": 4},   // style: pop|classic|box|karaoke ; position: bottom|center|top
  "background_music": {"path": "song.mp3", "volume": 0.14, "duck": true,   // optional; if the sheet has a # MUSIC section use its numbers
   "start_ms": 0, "loop": true, "fade_in_ms": 1500, "fade_out_ms": 2000,
   "volume_curve": [{"t_ms": 0, "volume": 0.08}, {"t_ms": 9000, "volume": 0.25}]}  // start_ms = where in the SONG to begin; volume_curve t_ms = time in the OUTPUT video (after your cuts), linear between points, replaces volume
 },
 "clips": [
  {"start": 12340, "end": 18900, "label": "hook",
   "speed": 1.0,                     // 0.5-4
   "zoom": {"start": 1.0, "end": 1.08, "x": 0.5, "y": 0.45},   // punch-in, x/y = zoom centre 0..1
   "crop": {"x": 0.42, "y": 0.5},    // reframe centre 0..1 (use the subj=x,y or face cx of the shot when changing aspect)
   "color_grade": "warm", "stabilize": false, "denoise_video": false, "sharpen": false, "vignette": false,
   "rotate_deg": 0,                  // small horizon fix, use the shot's tilt= value negated
   "audio_cleanup": true, "audio_gain_db": 0, "mute_audio": false,
   "transition_in": "cut",           // cut | fade_150ms | dip_to_black | flash_100ms
   "text_overlays": [{"text": "Day 1", "offset_ms": 0, "duration_ms": 2000, "position": "top", "size": 64}],
   "captions": true}                 // false = no captions on this clip
 ]
}
Music: path = the file name given in the # MUSIC section. Swell the music where the video has no speech, keep it low under speech.
MUSIC FOR THE WHOLE VIDEO: the song may be much shorter than the video (3 min song, 1 h video). Do NOT just start it once and let it
repeat blindly, and do NOT score only the first minutes. Walk through the WHOLE video shot by shot and give background_music a
"segments" list that covers it from first to last second, changing the music wherever the scene, mood, energy or visuals change:
   "segments": [
    {"video_start_ms": 0,     "video_end_ms": 95000,  "song_start_ms": 0,      "label": "calm intro"},
    {"video_start_ms": 95000, "video_end_ms": 240000, "song_start_ms": 61000,  "song_end_ms": 83000, "gain": 1.0, "crossfade_ms": 800, "label": "chase, loud part of the song, repeated"},
    {"video_start_ms": 240000,"video_end_ms": 610000, "song_start_ms": 0,      "gain": 0.7, "crossfade_ms": 2500, "label": "quiet walk"}
   ]
 - video_start_ms/video_end_ms = time in the ORIGINAL video (they are mapped through your cuts for you). Use out_start_ms/out_end_ms instead
   only if you prefer time in the OUTPUT video. Segments in order, no overlap; a gap is filled by the previous segment, the last one runs to the end.
 - song_start_ms = where in the SONG this segment begins (use a beat/section start from the # MUSIC block). song_end_ms is optional: if you
   give it, that song region (e.g. one chorus or whole bars) repeats until the segment ends; if you leave it out, the song plays to its end
   and then starts over from 0. Pick a different song region for each new scene or mood: quiet sections under dialogue / calm shots,
   loud sections for action, drops on big visual changes. Cutting hard (crossfade_ms 0-200) at a scene change is fine; use 1000-3000 for smooth mood changes.
 - gain 0-2 (relative to background_music.volume), crossfade_ms 0-6000 (blend with the previous segment), loop true|false.
 - Re-using the same song region in several far-apart segments is fine. Aim for one segment per scene / mood change, not one per shot (max 80).
Rules: keep each clip >= 400 ms; end > start; max 400 clips; leave unused keys out; keep the user's requested total length.
"""

_ALIASES_START = ("start_ms", "startMs", "start", "source_start", "in", "from", "t0")
_ALIASES_END = ("end_ms", "endMs", "end", "source_end", "out", "to", "t1")

COLOR_PRESETS = {
    "vivid": {"contrast": 1.08, "saturation": 1.24, "gamma": 0.98},
    "warm": {"brightness": 0.01, "contrast": 1.06, "saturation": 1.08, "gamma_r": 0.95, "gamma_b": 1.05},
    "cool": {"contrast": 1.08, "saturation": 1.05, "gamma_r": 1.05, "gamma_b": 0.95},
    "cinematic": {"brightness": -0.02, "contrast": 1.15, "saturation": 0.92, "gamma": 1.03},
    "pop": {"brightness": 0.02, "contrast": 1.12, "saturation": 1.18, "gamma": 0.96},
    "bw": {"contrast": 1.18, "saturation": 0.0},
}
_EQ_LIMITS = {
    "brightness": (-0.5, 0.5), "contrast": (0.3, 2.5), "saturation": (0.0, 3.0), "gamma": (0.3, 3.0),
    "gamma_r": (0.3, 3.0), "gamma_g": (0.3, 3.0), "gamma_b": (0.3, 3.0),
}
SCENE_PRESETS = {
    "landscape": {"color_grade": {"brightness": -0.01, "contrast": 1.09, "saturation": 1.12, "gamma": 0.98}, "sharpen": True},
    "driving": {"color_grade": {"contrast": 1.08, "saturation": 1.05, "gamma": 0.98}, "audio_cleanup": True},
    "walk": {"stabilize": True},
    "night": {"color_grade": {"brightness": 0.04, "contrast": 1.06, "gamma": 1.08}, "denoise_video": True},
    "shock": {"transition_in": "flash_100ms", "zoom": {"start": 1.0, "end": 1.08}},
}
_TRANSITIONS = {
    "cut": "cut", "": "cut", "none": "cut",
    "fade": "fade_150ms", "fade_150ms": "fade_150ms", "crossfade": "fade_150ms", "dissolve": "fade_150ms",
    "dip": "dip_to_black", "dip_to_black": "dip_to_black", "fade_black": "dip_to_black",
    "flash": "flash_100ms", "flash_100ms": "flash_100ms",
}
_POSITIONS = {"bottom": "bottom", "b": "bottom", "bottom_center": "bottom", "center": "center", "c": "center", "middle": "center",
              "top": "top", "t": "top", "top_center": "top"}


def normalize_color_grade(g):
    """str preset name or dict -> clean dict of eq params, or None"""
    if not g:
        return None
    if isinstance(g, str):
        if g.strip().lower() in ("", "none"):
            return None
        base = COLOR_PRESETS.get(g.strip().lower())
        if not base:
            raise ValueError(f"Unknown color_grade '{g}'. Use one of: {', '.join(COLOR_PRESETS)}")
        return dict(base)
    if isinstance(g, dict):
        out = {}
        for k, val in g.items():
            if k not in _EQ_LIMITS or _num(val) is None:
                raise ValueError(f"Bad color_grade entry '{k}': {val!r}")
            out[k] = clamp(_num(val), *_EQ_LIMITS[k])
        return out or None
    raise ValueError(f"color_grade must be a preset name or an object, got {g!r}")


def _norm_resolution(v):
    s = str(v or "source").strip().lower()
    if s in ("source", "original", "same", "auto", ""):
        return "source"
    named = {"reel": "1080x1920", "vertical": "1080x1920", "9:16": "1080x1920", "story": "1080x1920", "shorts": "1080x1920",
             "landscape": "1920x1080", "16:9": "1920x1080", "hd": "1280x720", "fhd": "1920x1080", "720p": "1280x720", "1080p": "1920x1080",
             "square": "1080x1080", "1:1": "1080x1080", "4k": "3840x2160"}
    if s in named:
        return named[s]
    m = re.match(r"^(\d{2,5})\s*[x*:]\s*(\d{2,5})$", s)
    if m:
        w, h = int(m.group(1)), int(m.group(2))
        w -= w % 2
        h -= h % 2
        if 64 <= w <= 7680 and 64 <= h <= 7680:
            return f"{w}x{h}"
    raise ValueError(f"Unknown or out-of-range resolution '{v}'")


def _norm_xy(d, default_x=0.5, default_y=0.5):
    if not isinstance(d, dict):
        return None
    x = _num(d.get("x", d.get("cx")), default_x)
    y = _num(d.get("y", d.get("cy")), default_y)
    return {"x": clamp(x, 0.0, 1.0), "y": clamp(y, 0.0, 1.0)}


def extract_json(text):
    """first JSON value in a text that may contain chatter / markdown fences around it (AI answers)"""
    txt = str(text).strip().lstrip("\ufeff")
    dec = json.JSONDecoder()
    first_err = None
    for m in re.finditer(r"[\[{]", txt):
        try:
            val, _ = dec.raw_decode(txt[m.start():])
        except json.JSONDecodeError as e:
            first_err = first_err or e
            continue
        if _plan_list(unwrap_plan(val)):
            return val
    if first_err:
        raise ValueError(f"The plan is not valid JSON ({first_err}). Ask the AI to answer with the JSON only.")
    raise ValueError("No JSON found in the plan file.")


def unwrap_plan(raw):
    """AI sometimes nests the plan: {"plan": {...}} / {"edit_plan": {...}} / {"result": {...}}"""
    for _ in range(3):
        if isinstance(raw, dict) and not _plan_list(raw):
            inner = next((raw[k] for k in ("plan", "edit_plan", "editPlan", "result", "edit", "output", "response") if isinstance(raw.get(k), (dict, list))), None)
            if inner is None:
                break
            raw = inner
        else:
            break
    return raw


def _plan_list(raw):
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for k in ("clips", "selected_clips", "segments", "edl", "timeline", "cuts"):
            if isinstance(raw.get(k), list):
                return raw[k]
    return []


def normalize_plan(raw, duration_ms):
    """
    Accepts the plan the AI wrote (or the Android Auto Video Editor JSON) and returns (plan, warnings).
    plan = {"global": {...clean...}, "clips": [{"id","start_ms","end_ms", ...clean...}]}
    Never crashes on a sloppy AI answer: bad clips are dropped / clamped and reported in warnings.
    """
    warns = []
    if isinstance(raw, str):
        raw = extract_json(raw)
    raw = unwrap_plan(raw)
    items = _plan_list(raw)
    if not items:
        raise ValueError("The plan has no clips. Expected {\"clips\": [{\"start\": ms, \"end\": ms}, ...]}.")

    # unit detection over every clip (AI sometimes answers in seconds)
    vals, ints_only, hint = [], True, None
    for c in items:
        if not isinstance(c, dict):
            continue
        ks, sv = _first(c, _ALIASES_START)
        ke, ev = _first(c, _ALIASES_END)
        if ks in ("start_ms", "startMs"):
            hint = "ms"
        for v in (sv, ev):
            n = _num(v)
            if n is not None:
                vals.append(n)
                if isinstance(v, float) and v != int(v):
                    ints_only = False
    if hint is None and ints_only:
        # integers that all make legal ms clips (>= 400 ms) are ms, even if all sit in the first second
        lengths = []
        for c in items:
            if isinstance(c, dict):
                a, b = _num(_first(c, _ALIASES_START)[1]), _num(_first(c, _ALIASES_END)[1])
                if a is not None and b is not None:
                    lengths.append(b - a)
        if lengths and min(lengths) >= 400:
            hint = "ms"
    unit = detect_unit(vals, duration_ms, ints_only, hint, plan=True)
    k = 1000.0 if unit == "s" else 1.0
    if unit == "s":
        warns.append("Clip times looked like seconds; converted to milliseconds.")

    g_in = {}
    if isinstance(raw, dict):
        g_in = raw.get("global") or raw.get("global_effects") or raw.get("settings") or {}
    g = _normalize_global(g_in if isinstance(g_in, dict) else {}, warns)

    if len(items) > 400:
        raise ValueError(f"Plan has {len(items)} clips; the maximum is 400.")
    clips = []
    for idx, c in enumerate(items, start=1):
        if not isinstance(c, dict):
            continue
        ks, sv = _first(c, _ALIASES_START)
        ke, ev = _first(c, _ALIASES_END)
        s, e = _num(sv), _num(ev)
        if s is None or e is None:
            warns.append(f"Clip {idx}: missing start/end, dropped.")
            continue
        s, e = int(round(s * k)), int(round(e * k))
        if duration_ms > 0:
            s0, e0 = s, e
            s, e = max(0, s), min(duration_ms, e)
            if (s, e) != (s0, e0):
                warns.append(f"Clip {idx}: {s0}-{e0} clamped to the video length ({s}-{e}).")
        if e - s < 100:
            warns.append(f"Clip {idx}: shorter than 100 ms after clamping, dropped.")
            continue
        clips.append(_normalize_clip(c, len(clips) + 1, s, e, warns))
    if not clips:
        raise ValueError("No usable clips after validation (all clips were empty or outside the video).")
    return {"schema": SCHEMA, "global": g, "clips": clips}, warns


def _normalize_global(g, warns):
    out = {}
    out["resolution"] = _norm_resolution(g.get("resolution", g.get("aspect", "source")))
    fit = str(g.get("fit") or "crop").lower()
    fit = "blur_pad" if fit in ("blur", "pad_blur") else fit
    if fit not in ("crop", "fit", "blur_pad"):
        raise ValueError(f"Unknown fit '{fit}'. Use crop, fit or blur_pad.")
    out["fit"] = fit
    fps = g.get("fps", "source")
    f = _num(fps)
    out["fps"] = "source" if (str(fps).lower() == "source" or f is None) else int(clamp(f, 10, 120))
    out["crf"] = int(clamp(_num(g.get("crf"), 18), 10, 30))
    preset = str(g.get("ffmpeg_preset") or "fast")
    if preset not in ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower"):
        raise ValueError(f"Unknown ffmpeg_preset '{preset}'")
    out["ffmpeg_preset"] = preset
    out["color_grade"] = normalize_color_grade(g.get("color_grade"))
    out["audio_cleanup"] = bool(g.get("audio_cleanup", False))
    out["normalize_audio_lufs"] = clamp(_num(g.get("normalize_audio_lufs"), -14.0), -30.0, -5.0)
    out["fade_out_end_ms"] = int(clamp(_num(g.get("fade_out_end_ms"), 0), 0, 5000))
    out["output_suffix"] = re.sub(r"[^A-Za-z0-9_.-]", "_", str(g.get("output_suffix", "_edit.mp4"))) or "_edit.mp4"
    if not out["output_suffix"].lower().endswith(".mp4"):
        out["output_suffix"] += ".mp4"

    cap = g.get("captions")
    if cap is True:
        cap = {"enabled": True}
    if isinstance(cap, dict) and cap.get("enabled", True):
        style = str(cap.get("style") or "pop").lower()
        if style not in ("pop", "classic", "box", "karaoke"):
            raise ValueError(f"Unknown captions.style '{style}'")
        pos = _POSITIONS.get(str(cap.get("position") or "bottom").lower())
        if not pos:
            raise ValueError(f"Unknown captions.position '{cap.get('position')}'")
        out["captions"] = {
            "enabled": True,
            "style": style,
            "position": pos,
            "max_words": int(clamp(_num(cap.get("max_words"), 4), 1, 10)),
            "font": str(cap.get("font", "")).strip()[:60],
            "font_size": int(clamp(_num(cap.get("font_size"), 0), 0, 400)),
        }
    else:
        out["captions"] = {"enabled": False}

    bg = g.get("background_music")
    if isinstance(bg, dict):
        pts = {}
        if len(bg.get("volume_curve") or []) > 24:
            raise ValueError("background_music.volume_curve has more than 24 points.")
        for pt in (bg.get("volume_curve") or []):
            if not isinstance(pt, dict):
                continue
            t, v = _num(pt.get("t_ms", pt.get("t"))), _num(pt.get("volume", pt.get("v")))
            if t is not None and v is not None:
                pts[int(max(0, t))] = clamp(v, 0.0, 2.0)
        out["background_music"] = {
            "path": str(bg.get("path", "")).strip(),
            "volume": clamp(_num(bg.get("volume"), 0.14), 0.0, 2.0),
            "duck": bool(bg.get("duck", True)),
            "start_ms": int(max(0, _num(bg.get("start_ms"), 0))),
            "loop": bool(bg.get("loop", True)),
            "fade_in_ms": int(clamp(_num(bg.get("fade_in_ms"), 0), 0, 10000)),
            "fade_out_ms": int(clamp(_num(bg.get("fade_out_ms"), 0), 0, 10000)),  # 0 = default (global fade_out_end_ms, min 0.8 s)
            "volume_curve": [[t / 1000.0, pts[t]] for t in sorted(pts)],
        }
        segs = []
        raw_segs = bg.get("segments") or bg.get("music_segments") or []
        if len(raw_segs) > 80:
            raise ValueError(f"background_music has {len(raw_segs)} segments; the maximum is 80.")
        for si, sg in enumerate(raw_segs, start=1):
            if not isinstance(sg, dict):
                continue
            d = {
                "label": str(sg.get("label", ""))[:40],
                "gain": clamp(_num(sg.get("gain", sg.get("volume")), 1.0), 0.0, 2.0),
                "crossfade_ms": int(clamp(_num(sg.get("crossfade_ms"), 1000), 0, 6000)),
                "loop": bool(sg.get("loop", True)),
            }
            for k in ("video_start_ms", "video_end_ms", "out_start_ms", "out_end_ms", "song_start_ms", "song_end_ms"):
                v = _num(sg.get(k))
                if v is not None:
                    d[k] = int(max(0, v))
            if "video_start_ms" not in d and "out_start_ms" not in d:
                warns.append(f"Music segment {si}: no video_start_ms / out_start_ms, dropped.")
                continue
            segs.append(d)
        if segs:
            out["background_music"]["segments"] = segs
    return out


def _normalize_clip(c, cid, s, e, warns):
    out = {"id": cid, "start_ms": s, "end_ms": e, "label": str(c.get("label", ""))[:60]}
    preset = str(c.get("scene_preset", "")).strip().lower()
    merged = {}
    if preset in SCENE_PRESETS:
        merged.update(SCENE_PRESETS[preset])
        out["scene_preset"] = preset
    elif preset:
        warns.append(f"Clip {cid}: unknown scene_preset '{preset}' ignored.")
    merged.update({k: v for k, v in c.items()})

    out["speed"] = clamp(_num(merged.get("speed"), 1.0), 0.25, 4.0)
    z = merged.get("zoom")
    if isinstance(z, dict):
        zs, ze = _num(z.get("start"), 1.0), _num(z.get("end"), 1.0)
        xy = _norm_xy(z) or {"x": 0.5, "y": 0.5}
        zs, ze = clamp(zs, 1.0, 2.5), clamp(ze, 1.0, 2.5)
        if abs(zs - 1.0) > 0.001 or abs(ze - 1.0) > 0.001:
            out["zoom"] = {"start": zs, "end": ze, "x": xy["x"], "y": xy["y"]}
    cr = _norm_xy(merged.get("crop"))
    if cr:
        out["crop"] = cr
    out["color_grade"] = normalize_color_grade(merged.get("color_grade"))
    cb = merged.get("color_balance")
    if isinstance(cb, dict):
        allowed = ("rs", "gs", "bs", "rm", "gm", "bm", "rh", "gh", "bh")
        d = {k: clamp(_num(cb[k], 0.0), -1.0, 1.0) for k in allowed if k in cb and _num(cb[k]) is not None}
        if d:
            out["color_balance"] = d
    for k in ("stabilize", "denoise_video", "sharpen", "vignette", "mute_bgm", "mute_audio"):
        if merged.get(k):
            out[k] = True
    out["rotate_deg"] = clamp(_num(merged.get("rotate_deg"), 0.0), -15.0, 15.0)
    if "audio_cleanup" in merged:
        out["audio_cleanup"] = bool(merged.get("audio_cleanup"))
    out["audio_gain_db"] = clamp(_num(merged.get("audio_gain_db"), 0.0), -30.0, 24.0)
    tr = str(merged.get("transition_in", "cut")).strip().lower()
    if tr not in _TRANSITIONS:
        warns.append(f"Clip {cid}: unknown transition '{tr}' -> cut.")
    out["transition_in"] = _TRANSITIONS.get(tr, "cut")
    for k in ("fade_in_ms", "fade_out_ms"):
        v = _num(merged.get(k))
        if v is not None and v > 0:
            out[k] = int(clamp(v, 10, 3000))
    ovs = []
    if len(merged.get("text_overlays") or []) > 8:
        raise ValueError(f"Clip {cid}: more than 8 text_overlays.")
    for ov in (merged.get("text_overlays") or []):
        if not isinstance(ov, dict):
            continue
        t = str(ov.get("text", "")).strip()
        if not t:
            continue
        ovs.append({
            "text": t[:200],
            "offset_ms": int(max(0, _num(ov.get("offset_ms"), 0))),
            "duration_ms": int(clamp(_num(ov.get("duration_ms"), 2500), 200, 60000)),
            "position": _POSITIONS.get(str(ov.get("position", ov.get("safe_zone", "bottom"))).lower(), "bottom"),
            "size": int(clamp(_num(ov.get("size", ov.get("font_size")), 0), 0, 300)),
        })
    if ovs:
        out["text_overlays"] = ovs
    out["captions"] = bool(merged.get("captions", True))
    return out


# ----------------------------------------------------------------------------------------------------------------
# music segments: where in the OUTPUT video each piece of the song plays, and which part of the song it plays
# ----------------------------------------------------------------------------------------------------------------


def _src_to_out_start(t, clips):
    best, cur = None, 0.0
    for c in clips:
        if c["end_ms"] > t:
            pos = cur + max(0.0, t - c["start_ms"]) / c["speed"]
            best = pos if best is None else min(best, pos)
        cur += (c["end_ms"] - c["start_ms"]) / c["speed"]
    return cur if best is None else best


def _src_to_out_end(t, clips):
    best, cur = 0.0, 0.0
    for c in clips:
        if c["start_ms"] < t:
            best = max(best, cur + (min(t, c["end_ms"]) - c["start_ms"]) / c["speed"])
        cur += (c["end_ms"] - c["start_ms"]) / c["speed"]
    return best


def resolve_music_segments(segs, clips, total_ms, song_ms, default_song_start=0, warns=None):
    """
    segs (normalized) -> list of {"a","b" (output ms, contiguous, cover a..total), "song_a","song_b","loop_whole",
    "gain","xf","loop","label"}.  Gaps are filled by extending the previous segment, the last segment runs to the end of the video.
    """
    warns = warns if warns is not None else []
    total_ms = float(total_ms)
    song_ms = max(1000, int(song_ms))
    rows = []
    for i, s in enumerate(segs, 1):
        if "out_start_ms" in s:
            a = float(s["out_start_ms"])
            b = float(s["out_end_ms"]) if "out_end_ms" in s else None
        else:
            a = _src_to_out_start(s["video_start_ms"], clips)
            b = _src_to_out_end(s["video_end_ms"], clips) if "video_end_ms" in s else None
        rows.append([a, b, s, i])
    rows.sort(key=lambda r: r[0])
    out = []
    for k, (a, b, s, i) in enumerate(rows):
        nxt = rows[k + 1][0] if k + 1 < len(rows) else total_ms
        if k == len(rows) - 1:
            if b is not None and b < total_ms - 1000:
                warns.append(f"Music segment {i}: ended before the video ended, extended to the end.")
            b = total_ms
        elif b is None or b > nxt or b < nxt - 1:
            if b is not None and b > nxt:
                warns.append(f"Music segment {i}: overlapped the next one, cut at the next start.")
            b = nxt  # gap -> previous segment continues
        a = clamp(a, 0.0, total_ms)
        b = clamp(b, 0.0, total_ms)
        if out:
            a = max(a, out[-1]["b"])  # strictly after the previous one (crossfade handles the blend)
        if b - a < 300:
            warns.append(f"Music segment {i}: shorter than 300 ms after mapping to the output, dropped.")
            continue
        ss = int(clamp(s.get("song_start_ms", default_song_start if not out else 0), 0, song_ms - 500))
        if "song_end_ms" in s:
            se = int(clamp(s["song_end_ms"], ss + 500, song_ms))
            whole = False
        else:
            se, whole = song_ms, True
        out.append({"a": a, "b": b, "song_a": ss, "song_b": se, "loop_whole": whole, "gain": s["gain"],
                    "xf": s["crossfade_ms"], "loop": s["loop"], "label": s["label"]})
    # a first segment that starts late is allowed (music enters later), but gaps inside were already filled above
    for k in range(1, len(out)):
        out[k - 1]["b"] = out[k]["a"]
    return out
