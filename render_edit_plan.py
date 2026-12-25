#!/usr/bin/env python3
"""
render_edit_plan.py  (v4)  -  video + edit-plan JSON (written by an AI from the signal sheet) -> finished mp4.

    python render_edit_plan.py VIDEO PLAN.json [--transcript T.json] [--music song.mp3] [--out out.mp4] [--dry-run]
    (no arguments = file picker windows)

Needs FFmpeg (ffmpeg + ffprobe on PATH, a normal "full" Windows build has libass for captions) and edit_common.py in the same folder.

What it does per clip (everything optional, set by the plan):
  exact cut, speed, stabilise, denoise, horizon fix, reframe to reel / square / landscape (crop follows the subject, bars, or blurred
  background), animated punch-in zoom, colour grade, sharpen, vignette, captions from the transcript (ASS, burned in), text titles,
  fades / flash transitions, audio clean-up + gain.  Then: joins all clips (no re-encode of the picture), loudness-normalises,
  optionally mixes background music that ducks under speech.

The plan format is defined once in edit_common.py (PLAN_SPEC_TEXT) and is the same text that the sheet program puts in the sheet,
so whatever the AI answers is understood here. Sloppy answers are repaired (seconds vs ms, markdown fences, missing keys) and
every repair is printed as a warning instead of crashing.
"""
import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

from edit_common import fmt_clock, load_transcript, normalize_plan, probe_audio, probe_video, resolve_music_segments

VERSION = "v4"


# ----------------------------------------------------------------------------------------------------------------
# ffmpeg helpers
# ----------------------------------------------------------------------------------------------------------------

class FFError(RuntimeError):
    def __init__(self, desc, stderr):
        super().__init__(f"FFmpeg failed ({desc}):\n{stderr[-2200:]}")
        self.stderr = stderr


def run_ff(cmd, desc, cwd=None):
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", cwd=cwd)
    if res.returncode != 0:
        raise FFError(desc, res.stderr)
    return res


def fps_string(fps):
    """29.97 -> '30000/1001' so frame timing stays exact"""
    f = Fraction(float(fps)).limit_denominator(1001)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def build_atempo_chain(speed):
    out, r = [], float(speed)
    while r > 2.0:
        out.append("atempo=2.0")
        r /= 2.0
    while r < 0.5:
        out.append("atempo=0.5")
        r /= 0.5
    if abs(r - 1.0) > 0.001:
        out.append(f"atempo={r:.4f}")
    return out


def music_volume_expr(vol, curve):
    """curve = [[t_seconds, volume], ...] sorted -> ffmpeg expression of t, linear between points; constant vol when no curve"""
    if not curve:
        return f"{vol:.3f}"
    expr = f"{curve[-1][1]:.3f}"
    for i in range(len(curve) - 1, 0, -1):
        t0, v0 = curve[i - 1]
        t1, v1 = curve[i]
        expr = f"if(lt(t,{t1:.3f}),{v0:.3f}+({v1 - v0:.3f})*(t-{t0:.3f})/{t1 - t0:.3f},{expr})"
    return f"if(lt(t,{curve[0][0]:.3f}),{curve[0][1]:.3f},{expr})"


def build_music_bed(song, segs, total_s, tmp):
    """
    Plays the song as a SCORE: every segment = one region of the song placed on the output timeline (looped if the segment is longer
    than the region, cross-faded into its neighbours).  -> one stereo 48 kHz wav as long as the finished video.
    """
    tmp = Path(tmp)
    units = {}

    def unit(a_ms, b_ms):
        b_ms = max(int(a_ms) + 100, int(b_ms))  # never a zero / negative length
        key = (a_ms, b_ms)
        if key not in units:
            p = tmp / f"mu_{len(units):03d}.wav"
            run_ff(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{a_ms / 1000.0:.3f}", "-t", f"{(b_ms - a_ms) / 1000.0:.3f}",
                    "-i", str(song), "-vn", "-ar", "48000", "-ac", "2", str(p)], "music region")
            units[key] = p.name
        return units[key]

    placed = []
    for i, sg in enumerate(segs):
        xp = min(sg["xf"], (sg["b"] - sg["a"]) / 2.0) if i > 0 else 0.0
        nx = segs[i + 1] if i + 1 < len(segs) else None
        xn = min(nx["xf"], (nx["b"] - nx["a"]) / 2.0, (sg["b"] - sg["a"]) / 2.0) if nx else 0.0
        t0 = max(0.0, sg["a"] - xp / 2.0) / 1000.0
        t1 = (sg["b"] + xn / 2.0) / 1000.0
        L = max(0.1, t1 - t0)
        fi = max(xp / 1000.0, 0.015 if i > 0 else 0.0)
        fo = max(xn / 1000.0, 0.015)
        head = unit(sg["song_a"], sg["song_b"])
        region_s = (sg["song_b"] - sg["song_a"]) / 1000.0
        # constant-power fades (qsin): a cross-faded pair of different music keeps the same loudness instead of dipping
        fx = (f"volume={sg['gain']:.3f},afade=t=in:st=0:d={fi:.3f}:curve=qsin,"
              f"afade=t=out:st={max(0.0, L - fo):.3f}:d={fo:.3f}:curve=qsin")
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", head]
        if sg["loop"] and L > region_s + 0.01:
            if sg["loop_whole"]:
                again = unit(0, sg["song_b"])  # song reached its end -> start again from the top
                loop_s = sg["song_b"] / 1000.0
                reps = int(math.ceil((L - region_s) / max(0.5, loop_s))) + 1  # finite repeat count: same result on every FFmpeg version
                cmd += ["-stream_loop", str(reps), "-i", again, "-filter_complex", f"[0:a][1:a]concat=n=2:v=0:a=1,{fx}[o]", "-map", "[o]"]
            else:
                reps = int(math.ceil(L / max(0.5, region_s))) + 1
                cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-stream_loop", str(reps), "-i", head, "-af", fx]
        else:
            cmd += ["-af", fx]
        name = f"mseg_{i + 1:03d}.wav"
        cmd += ["-t", f"{L:.3f}", "-ar", "48000", "-ac", "2", name]
        run_ff(cmd, f"music segment {i + 1}", cwd=str(tmp))
        placed.append((name, int(round(t0 * 1000))))

    ins, chains = [], []
    for k, (name, delay) in enumerate(placed):
        ins += ["-i", name]
        chains.append(f"[{k}:a]adelay={delay}|{delay}[m{k}]")
    mix = "".join(f"[m{k}]" for k in range(len(placed)))
    fc = ";".join(chains) + f";{mix}amix=inputs={len(placed)}:normalize=0:duration=longest,apad=whole_dur={total_s:.3f},atrim=end={total_s:.3f}[o]"
    bed = tmp / "music_bed.wav"
    run_ff(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"] + ins + ["-filter_complex", fc, "-map", "[o]", "-t", f"{total_s:.3f}", "-ar", "48000", "-ac", "2", str(bed.name)],
           "music bed", cwd=str(tmp))
    return bed


def measure_rms(path, ranges_ms=None):
    import numpy as np
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"])
    a = np.frombuffer(raw, dtype=np.float32)
    if ranges_ms:
        parts = [a[max(0, int(s * 16)):min(a.size, int(e * 16))] for s, e in ranges_ms if e > s]
        parts = [x for x in parts if x.size > 0]
        if parts:
            a = np.concatenate(parts)
    return float(np.sqrt(np.mean(a * a))) if a.size else 0.0


def eq_filter(grade):
    if not grade:
        return None
    parts = [f"{k}={float(v):.3f}" for k, v in grade.items()]
    return "eq=" + ":".join(parts) if parts else None


# ----------------------------------------------------------------------------------------------------------------
# captions / titles as ASS (one mechanism for everything drawn on screen: no drawtext escaping, no font-path trouble on Windows)
# ----------------------------------------------------------------------------------------------------------------

def ass_time(ms):
    ms = max(0, int(round(ms)))
    cs = (ms // 10) % 100
    s = (ms // 1000) % 60
    m = (ms // 60000) % 60
    h = ms // 3600000
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def ass_escape(t):
    return re.sub(r"\s+", " ", str(t).replace("\\", "").replace("{", "(").replace("}", ")")).strip()


def pick_font(text_sample, requested):
    if requested:
        return requested
    if re.search(r"[\u0900-\u097F]", text_sample or ""):
        return "Nirmala UI"  # Hindi / Devanagari: Arial has no such glyphs
    return "Arial"


def caption_chunks(transcript, c_start, c_end, speed, max_words):
    """transcript segments -> word chunks with OUTPUT-time stamps for one clip.
    Segment-level transcripts have no word times: words are spread over the segment in proportion to their length."""
    cues = []
    for seg in transcript:
        if seg["e"] <= c_start or seg["s"] >= c_end:
            continue
        words = []
        if seg.get("words"):
            words = [(w["w"], w["s"], w["e"]) for w in seg["words"]]
        else:
            toks = seg["text"].split()
            if not toks:
                continue
            total = sum(len(t) + 1 for t in toks)
            span = max(1, seg["e"] - seg["s"])
            t = seg["s"]
            for tok in toks:
                d = span * (len(tok) + 1) / total
                words.append((tok, t, t + d))
                t += d
        words = [w for w in words if w[2] > c_start and w[1] < c_end]
        i = 0
        while i < len(words):
            grp = [words[i]]
            while len(grp) < max_words and i + len(grp) < len(words) and not re.search(r"[.!?\u0964]$", grp[-1][0]):
                grp.append(words[i + len(grp)])
            i += len(grp)
            cues.append(grp)
    out = []
    for gi, grp in enumerate(cues):
        s = max(grp[0][1], c_start)
        e = min(grp[-1][2], c_end)
        if gi + 1 < len(cues):  # keep the caption until the next one starts if the gap is small (no flicker)
            nxt = max(cues[gi + 1][0][1], c_start)
            if 0 <= nxt - e <= 350:
                e = nxt
        if e - s < 250:
            e = min(c_end, s + 250)
        if e <= s:
            continue
        out.append({
            "s": (s - c_start) / speed, "e": (e - c_start) / speed,
            "words": [(ass_escape(w[0]), max(1, (min(w[2], c_end) - max(w[1], c_start)) / speed)) for w in grp if ass_escape(w[0])],
        })
    return [c for c in out if c["words"]]


def build_ass(W, H, caption_cues, cap_cfg, overlays, sample_text):
    base = min(W, H)
    font = pick_font(sample_text, cap_cfg.get("font", "") if cap_cfg else "")
    style = (cap_cfg or {}).get("style", "pop")
    pos = (cap_cfg or {}).get("position", "bottom")
    size = (cap_cfg or {}).get("font_size") or int(round(base * (0.066 if style in ("pop", "karaoke") else 0.052)))
    align = {"bottom": 2, "center": 5, "top": 8}.get(pos, 2)
    margin_v = int(round(H * (0.10 if pos == "bottom" else 0.08 if pos == "top" else 0)))
    ov_size = int(round(base * 0.075))
    hdr = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0", "ScaledBorderAndShadow: yes", "",
        "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,"
        "ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding",
    ]
    out_w = max(2, int(round(base * 0.006)))
    styles = {
        "pop": f"Style: Cap,{font},{size},&H00FFFFFF,&H0000E5FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{out_w * 2},{out_w},{align},{int(W * 0.06)},{int(W * 0.06)},{margin_v},1",
        "karaoke": f"Style: Cap,{font},{size},&H0000E5FF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,{out_w * 2},{out_w},{align},{int(W * 0.06)},{int(W * 0.06)},{margin_v},1",
        "classic": f"Style: Cap,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,0,0,0,0,100,100,0,0,1,{out_w},{out_w},{align},{int(W * 0.06)},{int(W * 0.06)},{margin_v},1",
        "box": f"Style: Cap,{font},{size},&H00FFFFFF,&H00FFFFFF,&HA0000000,&HA0000000,-1,0,0,0,100,100,0,0,3,{int(base * 0.012)},0,{align},{int(W * 0.06)},{int(W * 0.06)},{margin_v},1",
    }
    hdr.append(styles.get(style, styles["pop"]))
    hdr.append(f"Style: Ttl,{font},{ov_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&HA0000000,-1,0,0,0,100,100,0,0,3,{int(base * 0.014)},0,8,{int(W * 0.06)},{int(W * 0.06)},{int(H * 0.08)},1")
    hdr += ["", "[Events]", "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text"]
    ev = []
    for c in caption_cues:
        if style == "karaoke":
            text = "".join(f"{{\\kf{max(1, int(round(d / 10)))}}}{w} " for w, d in c["words"]).strip()
        else:
            text = " ".join(w for w, _ in c["words"])
        if style == "pop":
            text = "{\\fscx82\\fscy82\\t(0,110,\\fscx100\\fscy100)}" + text
        ev.append(f"Dialogue: 1,{ass_time(c['s'])},{ass_time(c['e'])},Cap,,0,0,0,,{text}")
    pos_align = {"bottom": 2, "center": 5, "top": 8}
    for o in overlays:
        al = pos_align.get(o["position"], 8)
        size_o = o["size"] or ov_size
        mv = {"bottom": int(H * 0.10), "center": 0, "top": int(H * 0.08)}[o["position"]]
        text = "{\\an%d\\fs%d\\fad(120,160)}" % (al, size_o) + ass_escape(o["text"])
        ev.append(f"Dialogue: 2,{ass_time(o['offset_ms'])},{ass_time(o['offset_ms'] + o['duration_ms'])},Ttl,,0,0,{mv},,{text}")
    return "\n".join(hdr + ev) + "\n"


# ----------------------------------------------------------------------------------------------------------------
# one clip -> one segment file
# ----------------------------------------------------------------------------------------------------------------

def reframe_filters(sw, sh, W, H, fit, crop):
    """-> (kind, list/str) : 'chain' filters that bring the (already rotated) source to W x H"""
    if abs(sw / sh - W / H) < 0.01:
        return "chain", [f"scale={W}:{H}:flags=lanczos"]
    if fit == "fit":
        return "chain", [f"scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos", f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black"]
    if fit == "blur_pad":
        return "blur", None
    cx = (crop or {}).get("x", 0.5)
    cy = (crop or {}).get("y", 0.5)
    if sw / sh > W / H:
        ch = sh
        cw = int(round(sh * W / H / 2.0)) * 2
    else:
        cw = sw
        ch = int(round(sw * H / W / 2.0)) * 2
    cw, ch = min(cw, sw - sw % 2), min(ch, sh - sh % 2)
    x = int(round(min(max(cx * sw - cw / 2.0, 0), sw - cw)))
    y = int(round(min(max(cy * sh - ch / 2.0, 0), sh - ch)))
    return "chain", [f"crop={cw}:{ch}:{x}:{y}", f"scale={W}:{H}:flags=lanczos"]


def build_clip_graph(clip, g, ctx, is_last, next_is_dip, zoom_mode, use_subs, ass_name):
    """-> (filter_complex string, out_dur_s)"""
    W, H, sw, sh = ctx["W"], ctx["H"], ctx["sw"], ctx["sh"]
    fps_s = ctx["fps_s"]
    fpsf = ctx["fps"]
    speed = clip["speed"]
    dur_in = (clip["end_ms"] - clip["start_ms"]) / 1000.0
    out_dur = max(1.0 / fpsf, round(dur_in / speed * fpsf) / fpsf)  # whole number of frames: picture and sound end together, no gaps between clips

    pre = []
    if abs(speed - 1.0) > 0.001:
        pre.append(f"setpts=PTS/{speed:.5f}")
    pre.append(f"fps={fps_s}")
    if clip.get("stabilize"):
        pre.append("deshake=edge=mirror")
    if clip.get("denoise_video"):
        pre.append("hqdn3d=1.5:1.5:4:4")
    rot = clip.get("rotate_deg", 0.0)
    cur_w, cur_h = sw, sh
    if abs(rot) > 0.1:
        a = math.radians(abs(rot))
        cover = math.cos(a) + math.sin(a) * max(sw / sh, sh / sw)  # zoom needed to hide the black corners
        pre.append(f"rotate={math.radians(rot):.5f}:ow=iw:oh=ih:fillcolor=black:bilinear=1")
        pre.append(f"scale=trunc(iw*{cover:.4f}/2)*2:trunc(ih*{cover:.4f}/2)*2")
        pre.append(f"crop={sw}:{sh}")
    kind, rf = reframe_filters(cur_w, cur_h, W, H, g["fit"], clip.get("crop"))

    v = "[0:v:0]" + ",".join(pre)
    if kind == "blur":
        v += (f",split=2[bg][fg];[bg]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
              f"boxblur={max(8, min(W, H) // 40)}:2,eq=brightness=-0.06[bgb];"
              f"[fg]scale={W}:{H}:force_original_aspect_ratio=decrease:flags=lanczos[fgs];[bgb][fgs]overlay=(W-w)/2:(H-h)/2")
    else:
        v += "," + ",".join(rf)

    post = []
    zm = clip.get("zoom")
    if zm:
        z0, z1, zx, zy = zm["start"], zm["end"], zm["x"], zm["y"]
        if zoom_mode == "scale":
            z = f"({z0:.4f}+({z1 - z0:.4f})*min(t/{out_dur:.4f},1))"
            post.append(f"scale=w='trunc({W}*{z}/2)*2':h='trunc({H}*{z}/2)*2':eval=frame:flags=bicubic")
            post.append(f"crop={W}:{H}:x='(iw-{W})*{zx:.3f}':y='(ih-{H})*{zy:.3f}'")
        else:
            n = max(1, int(round(out_dur * fpsf)))
            post.append(f"scale={W * 2}:{H * 2}")
            post.append(f"zoompan=z='{z0:.4f}+({z1 - z0:.4f})*on/{n}':x='(iw-iw/zoom)*{zx:.3f}':y='(ih-ih/zoom)*{zy:.3f}':d=1:s={W}x{H}:fps={fps_s}")
    eq = eq_filter(clip.get("color_grade") or g.get("color_grade"))
    if eq:
        post.append(eq)
    cb = clip.get("color_balance")
    if cb:
        post.append("colorbalance=" + ":".join(f"{k}={v_:.3f}" for k, v_ in cb.items()))
    if clip.get("sharpen"):
        post.append("unsharp=5:5:0.45:5:5:0.0")
    if clip.get("vignette"):
        post.append("vignette=PI/5")
    post.append("setsar=1")
    if use_subs and ass_name:
        post.append(f"subtitles=filename={ass_name}")

    # fades (video + audio)
    a_f = []
    tr = clip.get("transition_in", "cut")
    if clip.get("fade_in_ms"):
        d = min(out_dur * 0.4, clip["fade_in_ms"] / 1000.0)
        post.append(f"fade=t=in:st=0:d={d:.3f}")
        a_f.append(f"afade=t=in:st=0:d={d:.3f}")
    elif tr == "dip_to_black":
        d = min(0.55, out_dur * 0.25)
        post.append(f"fade=t=in:st=0:d={d:.3f}")
        a_f.append(f"afade=t=in:st=0:d={d:.3f}")
    elif tr == "fade_150ms":
        post.append("fade=t=in:st=0:d=0.15")
        a_f.append("afade=t=in:st=0:d=0.06")
    elif tr == "flash_100ms":
        post.append("fade=t=in:st=0:d=0.10:color=white")
        a_f.append("afade=t=in:st=0:d=0.02")
    else:
        a_f.append("afade=t=in:st=0:d=0.015")
    if is_last and g["fade_out_end_ms"] > 0:
        d = min(out_dur * 0.9, g["fade_out_end_ms"] / 1000.0)
        st = max(0.0, out_dur - d)
        post.append(f"fade=t=out:st={st:.3f}:d={d:.3f}")
        a_f.append(f"afade=t=out:st={st:.3f}:d={d:.3f}")
    elif clip.get("fade_out_ms"):
        d = min(out_dur * 0.4, clip["fade_out_ms"] / 1000.0)
        st = max(0.0, out_dur - d)
        post.append(f"fade=t=out:st={st:.3f}:d={d:.3f}")
        a_f.append(f"afade=t=out:st={st:.3f}:d={d:.3f}")
    elif next_is_dip:
        d = min(0.55, out_dur * 0.25)
        st = max(0.0, out_dur - d)
        post.append(f"fade=t=out:st={st:.3f}:d={d:.3f}")
        a_f.append(f"afade=t=out:st={st:.3f}:d={d:.3f}")
    else:
        a_f.append(f"afade=t=out:st={max(0.0, out_dur - 0.015):.3f}:d=0.015")
    post.append("format=yuv420p")
    v += "," + ",".join(post) + "[vout]"

    # audio
    a_src = "[0:a:0]" if ctx["has_audio"] else "[1:a:0]"
    af = ["aresample=48000", "aformat=sample_fmts=fltp:channel_layouts=stereo"]
    if ctx["has_audio"]:
        af += build_atempo_chain(speed)
        if clip.get("mute_audio"):
            af.append("volume=0")
        else:
            use_clean = clip.get("audio_cleanup", g.get("audio_cleanup", False))
            if use_clean:
                af += ["highpass=f=80", "afftdn=nr=10:nf=-40", "acompressor=threshold=-20dB:ratio=3:attack=10:release=120:makeup=2"]
            if abs(clip.get("audio_gain_db", 0.0)) > 0.05:
                af.append(f"volume={clip['audio_gain_db']:.2f}dB")
    af += a_f
    af += [f"apad=whole_dur={out_dur:.4f}", f"atrim=end={out_dur:.4f}", "asetpts=PTS-STARTPTS"]  # audio length == video length: no drift across clips
    a = a_src + ",".join(af) + "[aout]"
    return v + ";" + a, out_dur


def encode_clip(video, clip, g, ctx, is_last, next_is_dip, tmp, seg_path, transcript, cap_cfg):
    start_s = clip["start_ms"] / 1000.0
    dur_in = (clip["end_ms"] - clip["start_ms"]) / 1000.0
    speed = clip["speed"]

    # captions + titles for this clip (times relative to the clip, output timeline)
    cues = []
    # captions deferred to add_images.py via exported .ass
    cues = []
    overlays = clip.get("text_overlays") or []
    ass_name = None
    if cues or overlays:
        sample = " ".join(w for c in cues for w, _ in c["words"]) + " " + " ".join(o["text"] for o in overlays)
        ass_name = f"cap_{clip['id']:03d}.ass"
        (tmp / ass_name).write_text(build_ass(ctx["W"], ctx["H"], cues, cap_cfg if cap_cfg.get("enabled") else {}, overlays, sample), encoding="utf-8")

    graph, out_dur = build_clip_graph(clip, g, ctx, is_last, next_is_dip, "scale", bool(ass_name), ass_name)
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{start_s:.3f}", "-t", f"{dur_in:.3f}", "-i", str(video)]
    if not ctx["has_audio"]:
        cmd += ["-f", "lavfi", "-t", f"{out_dur:.3f}", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
    cmd += ["-filter_complex", graph, "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", g["ffmpeg_preset"], "-crf", str(g["crf"]), "-pix_fmt", "yuv420p", "-profile:v", "high",
            "-c:a", "flac", "-ar", "48000", "-ac", "2", "-t", f"{out_dur:.3f}", str(seg_path)]
    run_ff(cmd, f"clip {clip['id']}", cwd=str(tmp))
    return out_dur


# ----------------------------------------------------------------------------------------------------------------
# main render
# ----------------------------------------------------------------------------------------------------------------

def unique_path(p):
    if not p.exists():
        return p
    for i in range(2, 1000):
        q = p.with_name(f"{p.stem}_{i}{p.suffix}")
        if not q.exists():
            return q
    return p


def auto_transcript(video, plan_path):
    for name in (f"{video.stem}.json", f"{video.stem}.jsonl", f"{video.stem}_transcript.json", f"{video.stem}_timestamps.json", f"{video.stem}.srt"):
        p = video.with_name(name)
        if p.exists() and (plan_path is None or p.resolve() != Path(plan_path).resolve()):
            return p
    return None


def shifted_transcript(transcript, clip, offset_ms, out_ms):
    """transcript lines of one clip, re-timed to the finished video (start/end/words in ms)."""
    if clip.get("mute_audio"):
        return []
    a, b, speed = clip["start_ms"], clip["end_ms"], clip["speed"]

    def to_out(t):
        return int(round(offset_ms + min(out_ms, max(0.0, (t - a) / speed))))

    rows = []
    for seg in transcript:
        if seg["e"] <= a or seg["s"] >= b:
            continue
        words = seg.get("words")
        real = bool(words)
        if not real:  # sentence-level timing: spread words by length
            toks = seg["text"].split()
            total = sum(len(x) + 1 for x in toks) or 1
            t, words = float(seg["s"]), []
            for tok in toks:
                d = (seg["e"] - seg["s"]) * (len(tok) + 1) / total
                words.append({"w": tok, "s": t, "e": t + d})
                t += d
        kept = [w for w in words if a <= (w["s"] + w["e"]) / 2 < b]
        if kept:
            row = {"start_ms": to_out(kept[0]["s"]), "end_ms": to_out(kept[-1]["e"]),
                   "text": " ".join(w["w"] for w in kept)}
            if real:
                row["words"] = [{"word": w["w"], "start": to_out(w["s"]), "end": to_out(w["e"])} for w in kept]
            rows.append(row)
    return rows


def resolve_output_size(g, meta):
    sw, sh = meta["width"], meta["height"]
    if g["resolution"] == "source":
        return sw - sw % 2, sh - sh % 2
    w, h = g["resolution"].split("x")
    return int(w), int(h)


def render(video, plan_raw, transcript_path, music_path, out_path, dry_run, keep_tmp, tmp_root, plan_dir):
    video = Path(video).resolve()  # ffmpeg runs inside the temp folder, so every path must be absolute
    meta = probe_video(video)
    plan, warns = normalize_plan(plan_raw, meta["duration_ms"])
    g, clips = plan["global"], plan["clips"]
    W, H = resolve_output_size(g, meta)
    fps = meta["fps"] if g["fps"] == "source" else float(g["fps"])
    fps = min(max(fps, 10.0), 120.0)
    ctx = {"W": W, "H": H, "sw": meta["width"], "sh": meta["height"], "fps": fps, "fps_s": fps_string(fps), "has_audio": meta["has_audio"]}
    if meta["width"] < 2 or meta["height"] < 2:
        raise RuntimeError("Video has no usable picture size.")

    cap_cfg = g.get("captions", {"enabled": False})
    transcript = []
    if cap_cfg.get("enabled"):
        tp = transcript_path or auto_transcript(video, None)
        if tp:
            transcript = load_transcript(tp, meta["duration_ms"])
            print(f"Captions: {len(transcript)} transcript segments from {Path(tp).name}")
        if not transcript:
            warns.append("Captions are on in the plan but no transcript was found. Pass --transcript FILE. Rendering without captions.")

    spoken = transcript  # also used to write the re-timed transcript, even when captions are off
    if not spoken and (transcript_path or auto_transcript(video, None)):
        spoken = load_transcript(transcript_path or auto_transcript(video, None), meta["duration_ms"])

    bgm = g.get("background_music") or {}
    bgm_path = music_path or None
    if bgm_path:
        cand = Path(bgm_path)
        if not cand.is_absolute():
            tries = [Path(d) / cand for d in (plan_dir, video.parent, Path.cwd()) if d]
            cand = next((t for t in tries if t.exists()), tries[0] if tries else cand)
        bgm_path = cand.resolve() if cand.exists() else None
        if not bgm_path:
            raise FileNotFoundError(f"Background music file not found: {cand}")
    elif bgm:
        warns.append("Plan asks for background music but no file was given. Pass --music FILE.")

    total_out = sum((c["end_ms"] - c["start_ms"]) / 1000.0 / c["speed"] for c in clips)
    music_segs = []
    if False: pass
    print(f"\nVideo : {video.name}  {meta['width']}x{meta['height']} {meta['fps']:.2f}fps {fmt_clock(meta['duration_ms'], False)}  audio={'yes' if meta['has_audio'] else 'no'}")
    print(f"Output: {W}x{H} {fps:.2f}fps crf{g['crf']} fit={g['fit']}  clips={len(clips)}  length~{fmt_clock(total_out * 1000, False)}")
    if bgm_path:
        print(f"Music : {Path(bgm_path).name}  start={bgm.get('start_ms', 0)}ms vol={bgm.get('volume', 0.14):.2f} duck={'yes' if bgm.get('duck', True) else 'no'} "
              f"loop={'yes' if bgm.get('loop', True) else 'no'} curve={len(bgm.get('volume_curve') or [])} pts")
    if music_segs:
        print(f"Music plan: {len(music_segs)} segment(s) over the whole video (song {fmt_clock(song_ms, False)})")
        for k, m in enumerate(music_segs, 1):
            rep = "" if not m["loop"] else ("  (song restarts from 0:00 when it ends)" if m["loop_whole"] else "  (region repeats)")
            print(f"  m{k:>2}  video {fmt_clock(m['a'])}-{fmt_clock(m['b'])}  <-  song {fmt_clock(m['song_a'])}-{fmt_clock(m['song_b'])}  gain {m['gain']:.2f}  xfade {m['xf']}ms{rep}  {m['label']}")
    for w in warns:
        print("  warning:", w)
    print()
    print(" #  source                 out    speed  effects")
    for c in clips:
        fx = [k for k in ("zoom", "crop", "color_grade", "stabilize", "denoise_video", "sharpen", "vignette", "text_overlays", "mute_audio") if c.get(k)]
        if c["transition_in"] != "cut":
            fx.append(c["transition_in"])
        if abs(c["rotate_deg"]) > 0.1:
            fx.append(f"rot{c['rotate_deg']:+.1f}")
        print(f"{c['id']:>3}  {fmt_clock(c['start_ms'])}-{fmt_clock(c['end_ms'])}  {(c['end_ms'] - c['start_ms']) / 1000 / c['speed']:5.1f}s  {c['speed']:.2f}x  {','.join(fx)}  {c['label']}")
    if dry_run:
        print("\n(dry run: nothing rendered)")
        return None

    out_path = unique_path(Path(out_path).resolve() if out_path else video.with_name(video.stem + g["output_suffix"]))
    tmp = Path(tempfile.mkdtemp(prefix="penny_render_", dir=str(tmp_root) if tmp_root else None))
    t0 = time.time()
    try:
        segs, mute_ranges, cursor, retimed = [], [], 0.0, []
        for i, clip in enumerate(clips):
            is_last = i == len(clips) - 1
            nxt_dip = (not is_last) and clips[i + 1]["transition_in"] == "dip_to_black"
            seg = tmp / f"seg_{i + 1:03d}.mkv"
            done_before = time.time() - t0
            out_dur = encode_clip(video, clip, g, ctx, is_last, nxt_dip, tmp, seg, transcript, cap_cfg)
            if clip.get("mute_bgm"):
                mute_ranges.append((cursor, cursor + out_dur))
            retimed += shifted_transcript(spoken, clip, cursor * 1000.0, out_dur * 1000.0)
            cursor += out_dur
            segs.append(seg)
            frac = cursor / max(0.1, total_out)
            el = time.time() - t0
            eta = el / frac - el if frac > 0.02 else 0
            print(f"[{i + 1}/{len(clips)}] clip {clip['id']} done  ({frac * 100:.0f}%, ETA {int(eta // 60)}m{int(eta % 60):02d}s)")

        if music_segs:
            print("[music] building the music track from the plan ...")
            bgm_path = build_music_bed(bgm_path, music_segs, cursor, tmp)  # whole-video bed: already positioned, looped and cross-faded
            bgm = dict(bgm, start_ms=0, loop=False, volume=1.0)
            bgm_path = str(Path(bgm_path).resolve())

        (tmp / "list.txt").write_text("".join(f"file '{s.name}'\n" for s in segs), encoding="utf-8")
        total = cursor
        lufs = g["normalize_audio_lufs"]
        print("[final] joining clips + audio ...")

        if bgm_path:
            bgm = {"start_ms": 0, "loop": True, "duck": False, "volume": 0.50, "fade_in_ms": 0, "fade_out_ms": 0}
            if meta["has_audio"]:
                ranges = [(seg["s"], seg["e"]) for seg in spoken] if spoken else None
                sp_rms = measure_rms(video, ranges)
                mu_rms = measure_rms(bgm_path)
                if sp_rms > 1e-5 and mu_rms > 1e-5:
                    auto_vol = max(0.01, min(4.0, (sp_rms / 2.0) / mu_rms))
                    bgm["volume"] = auto_vol
                    print(f"[music] speech_rms={sp_rms:.4f}, music_rms={mu_rms:.4f}, target(1/2)={sp_rms / 2.0:.4f} -> volume={auto_vol:.3f} (loop=on, duck=off)")

        def final_cmd(use_norm, measure=False, measured=None):
            norm = f"loudnorm=I={lufs}:TP=-1.5:LRA=11" if use_norm else "anull"
            if use_norm and measured:  # second pass: apply the measured values linearly = no pumping on long edits
                norm += (f":measured_I={measured['input_i']}:measured_LRA={measured['input_lra']}:measured_TP={measured['input_tp']}"
                         f":measured_thresh={measured['input_thresh']}:offset={measured['target_offset']}:linear=true")
            if use_norm and measure:
                norm += ":print_format=json"
            base = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "info" if measure else "error", "-f", "concat", "-safe", "0", "-i", "list.txt"]
            if bgm_path:
                vol = float(bgm.get("volume", 0.30))
                base_expr = music_volume_expr(vol, bgm.get("volume_curve"))
                if mute_ranges:
                    cond = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in mute_ranges)
                    vexpr = f"volume='if(gt({cond},0),0,{base_expr})':eval=frame"
                else:
                    vexpr = f"volume='{base_expr}':eval=frame" if bgm.get("volume_curve") else f"volume={vol:.3f}"
                fade_d = (bgm.get("fade_out_ms") or 0) / 1000.0 or max(0.8, g["fade_out_end_ms"] / 1000.0)
                fade_d = min(fade_d, total)
                fi = min((bgm.get("fade_in_ms") or 0) / 1000.0, total)
                s0 = bgm.get("start_ms", 0) / 1000.0
                fin = f"afade=t=in:st=0:d={fi:.3f}," if fi > 0 else ""
                split = "asplit=2[sc][vo]" if bgm.get("duck", True) else "anull[vo]"  # unused asplit output = ffmpeg error
                fc = (f"[0:a]aresample=48000,aformat=channel_layouts=stereo,{split};"
                      f"[1:a]aresample=48000,aformat=channel_layouts=stereo,atrim=start={s0:.3f}:end={s0 + total:.3f},asetpts=PTS-STARTPTS,{fin}{vexpr},"
                      f"afade=t=out:st={max(0.0, total - fade_d):.3f}:d={fade_d:.3f}[bgm];")
                if bgm.get("duck", True):
                    fc += (f"[bgm][sc]sidechaincompress=threshold=0.08:ratio=3:attack=20:release=350[bd];"
                           f"[vo][bd]amix=inputs=2:normalize=0:duration=first,{norm}[aout]")
                else:
                    fc += f"[vo][bgm]amix=inputs=2:normalize=0:duration=first,{norm}[aout]"
                loop = ["-stream_loop", "-1"] if bgm.get("loop", True) else []
                if measure:
                    return base + loop + ["-i", str(bgm_path), "-filter_complex", fc, "-map", "[aout]", "-f", "null", "-"]
                return base + loop + ["-i", str(bgm_path), "-filter_complex", fc, "-map", "0:v:0", "-map", "[aout]",
                               "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(out_path)]
            if measure:
                return base + ["-map", "0:a:0", "-af", norm, "-f", "null", "-"]
            return base + ["-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy", "-af", norm,
                           "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-movflags", "+faststart", str(out_path)]

        use_norm = bool(meta["has_audio"]) or bool(bgm_path)  # music-only videos get levelled too
        if use_norm and not bgm_path:
            vd = subprocess.run(["ffmpeg", "-hide_banner", "-f", "concat", "-safe", "0", "-i", "list.txt", "-vn", "-af", "volumedetect", "-f", "null", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", cwd=str(tmp))
            m = re.search(r"max_volume:\s*(-inf|-?\d+(?:\.\d+)?)\s*dB", vd.stderr or "")
            if m and (m.group(1) == "-inf" or float(m.group(1)) < -60.0):
                print(f"      loudness normalisation skipped (confirmed silent audio, peak {m.group(1)} dB).")
                use_norm = False
        measured = None
        if use_norm:
            # two-pass loudness: measure the finished mix first, then apply with linear=true
            mres = run_ff(final_cmd(True, measure=True), "loudness measure", cwd=str(tmp))
            jm = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", mres.stderr or "")
            if not jm:
                raise RuntimeError("Two-pass loudness measurement returned no JSON stats.")
            cand = json.loads(jm[-1])
            keys = ("input_i", "input_lra", "input_tp", "input_thresh", "target_offset")
            if not all(k in cand and str(cand[k]).lstrip("-").replace(".", "", 1).isdigit() for k in keys):
                raise RuntimeError(f"Invalid loudness measurement values: {cand}")
            measured = cand
            print(f"      loudness measured: {cand['input_i']} LUFS -> target {lufs} (two-pass)")
        run_ff(final_cmd(use_norm, measured=measured), "final mux", cwd=str(tmp))
    finally:
        if keep_tmp:
            print("temp kept:", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)

    res = probe_video(out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\nDone: {out_path}\n  {fmt_clock(res['duration_ms'], False)} (planned {fmt_clock(total * 1000, False)}) | {res['width']}x{res['height']} | {size_mb:.1f} MB | {int(time.time() - t0)}s")
    if abs(res["duration_ms"] / 1000.0 - total) > 1.5:
        print("  warning: output length differs from the plan by more than 1.5 s.")
    if spoken:
        if not retimed:
            print(f"  WARNING: no spoken lines remain in {out_path.name} (all clips muted or without speech). "
                  "No transcript file written.")
        else:
            tr_out = out_path.with_suffix(".transcript.json")
            tr_out.write_text(json.dumps(retimed, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  transcript for this video: {tr_out.name}")
            if True:
                norm_tr=load_transcript(tr_out, res["duration_ms"])
                cues=caption_chunks(norm_tr, 0, res["duration_ms"], 1.0, cap_cfg.get("max_words", 4))
                if cues:
                    sample=" ".join(w for c in cues for w,_ in c["words"])
                    ass_dir=Path(r"C:\Shoby deathless laptop folder"); ass_dir.mkdir(parents=True, exist_ok=True); ass_out=ass_dir / out_path.with_suffix(".ass").name
                    ass_out.write_text(build_ass(W, H, cues, cap_cfg, [], sample), encoding="utf-8")
                    print(f"  captions for overlays: {ass_out.name}")
    return out_path


def pick_files_gui():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    v = filedialog.askopenfilename(title="Select the ORIGINAL video", filetypes=[("Video", "*.mp4 *.mkv *.mov *.webm *.avi *.m4v"), ("All", "*.*")])
    if not v:
        return None, None, None, None
    p = filedialog.askopenfilename(title="Select the edit plan JSON (the AI's answer saved as .json)", filetypes=[("JSON", "*.json *.txt"), ("All", "*.*")])
    if not p:
        return v, None, None, None
    t = filedialog.askopenfilename(title="Select transcript for captions (Cancel to skip)", filetypes=[("Transcript", "*.json *.jsonl *.srt *.vtt"), ("All", "*.*")])
    m = filedialog.askopenfilename(title="Select background music (Cancel to skip)", filetypes=[("Audio", "*.mp3 *.wav *.m4a *.aac *.ogg *.flac"), ("All", "*.*")])
    return v, p, (t or None), (m or None)


def main():
    ap = argparse.ArgumentParser(description=f"Render an AI edit plan {VERSION}")
    ap.add_argument("video", nargs="?")
    ap.add_argument("plan", nargs="?")
    ap.add_argument("--transcript", default=None)
    ap.add_argument("--music", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="check the plan and print the clip table, render nothing")
    ap.add_argument("--keep-temp", action="store_true")
    ap.add_argument("--tmp", default=None, help="folder for temporary files (needs free space ~ size of the result)")
    args = ap.parse_args()

    if args.video and args.plan:
        v, p, t, m = Path(args.video), Path(args.plan), args.transcript, args.music
    else:
        a, b, t, m = pick_files_gui()
        if not a or not b:
            print("Cancelled.")
            return
        v, p = Path(a), Path(b)
    if not v.exists():
        sys.exit(f"Video not found: {v}")
    if not p.exists():
        sys.exit(f"Plan not found: {p}")
    try:
        raw = p.read_text(encoding="utf-8-sig", errors="replace")
        render(v, raw, t, m, Path(args.out) if args.out else None, args.dry_run, args.keep_temp, args.tmp, p.parent)
    except (ValueError, json.JSONDecodeError) as e:
        sys.exit(f"Input problem: {e}")
    except (RuntimeError, FFError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    import os, sys
    if os.environ.get("SHEETCUT_GUI") != "1":
        sys.exit("Please start by running sheetcut_gui.py")
    main()
