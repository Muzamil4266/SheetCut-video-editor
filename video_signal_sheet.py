"""SheetCut 3.3 signal generator. Run through the GUI or use --help."""
import os
import time
STARTED=time.monotonic()
import argparse
import bisect
import heapq
import json
import math
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import cv2
import numpy as np

from edit_common import PLAN_SPEC_TEXT, fmt_clock, load_transcript, probe_audio, probe_video

warnings.filterwarnings("ignore", category=RuntimeWarning)
cv2.setNumThreads(1)

VERSION = "v4+actions3.3"
FILLER = {"ok", "okay", "yeah", "yes", "no", "uh", "um", "hm", "hmm", "mmm", "ah", "oh", "acha", "haan", "han"}


# ----------------------------------------------------------------------------------------------------------------
# generic helpers
# ----------------------------------------------------------------------------------------------------------------

def trim_utf8(text, max_bytes):
    raw = text.encode("utf-8")
    if len(raw) <= max_bytes:
        return text
    if max_bytes <= 3:
        return raw[:max(0, max_bytes)].decode("utf-8", errors="ignore")
    return raw[: max_bytes - 3].decode("utf-8", errors="ignore").rstrip() + "..."


def trim_chars(text, max_chars):
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max(0, max_chars)]
    cut = text.rfind("\n", 0, max_chars - 3)
    if cut > max_chars // 2:
        return text[:cut] + "\n..."
    return text[: max_chars - 3].rstrip() + "..."


def blen(s):
    return len(s.encode("utf-8"))


def read_exact(stream, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


def nz(x, d=0.0):
    try:
        x = float(x)
        return d if (math.isnan(x) or math.isinf(x)) else x
    except Exception:
        return d


def nmean(a, d=0.0):
    a = np.asarray(a, dtype=np.float64)
    a = a[~np.isnan(a)]
    return float(a.mean()) if a.size else d


def nmax(a, d=0.0):
    a = np.asarray(a, dtype=np.float64)
    a = a[~np.isnan(a)]
    return float(a.max()) if a.size else d


def nmed(a, d=0.0):
    a = np.asarray(a, dtype=np.float64)
    a = a[~np.isnan(a)]
    return float(np.median(a)) if a.size else d


def auto_sample_fps(duration_s):
    """about 14000 analysed frames at most, 4 fps for short clips, never below 0.4 fps"""
    if duration_s <= 0:
        return 4.0
    return float(max(0.4, min(4.0, 14000.0 / duration_s)))


def proc_size(w, h, max_dim=320):
    if w <= 0 or h <= 0:
        return 320, 180
    if w >= h:
        pw, ph = max_dim, int(round(h * max_dim / w / 2.0)) * 2
    else:
        ph, pw = max_dim, int(round(w * max_dim / h / 2.0)) * 2
    return max(64, pw), max(64, ph)


# ----------------------------------------------------------------------------------------------------------------
# colour naming + keyframe "deep math" (texture FFT/LBP, geometry/horizon/tilt, Lab layout + palette, light, UI)
# every analyser is wrapped: a failure on a weird frame (blank, 1 colour...) returns neutral values, never an exception
# ----------------------------------------------------------------------------------------------------------------

def color_name_lab(l_val, a_val, b_val):
    a = float(a_val) - 128.0
    b = float(b_val) - 128.0
    chroma = math.hypot(a, b)
    if l_val < 38:
        return "BLK"
    if chroma < 9.0:
        return "WHT" if l_val > 195 else ("GRY" if l_val > 90 else "DRK")
    deg = math.degrees(math.atan2(b, a)) % 360.0
    if 15 <= deg < 55:
        return "RED" if a > 20 else "BRN"
    if 55 <= deg < 85:
        return "ORG" if l_val > 105 else "BRN"
    if 85 <= deg < 118:
        return "YEL"
    if 118 <= deg < 178:
        return "GRN"
    if 178 <= deg < 228:
        return "CYN"
    if 228 <= deg < 305:
        return "BLU"
    return "PUR"


def lbp_map(gray):
    g = gray.astype(np.int16)
    c = g[1:-1, 1:-1]
    out = np.zeros_like(c, dtype=np.uint8)
    for bit, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        nb = g[1 + dy: g.shape[0] - 1 + dy, 1 + dx: g.shape[1] - 1 + dx]
        out |= ((nb >= c).astype(np.uint8) << bit)
    return out


def analyze_texture(gray):
    h, w = gray.shape
    if h < 16 or w < 16 or float(gray.std()) < 2.0:
        return {"tex": "FLAT", "ortho": 0.0, "hif": 0.0, "lbp": None}
    f = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32) - float(gray.mean())))
    power = np.abs(f) ** 2 + 1e-9
    yy, xx = np.mgrid[0:h, 0:w]
    dy = (yy - h // 2) / max(1.0, h / 2.0)
    dx = (xx - w // 2) / max(1.0, w / 2.0)
    r = np.hypot(dx, dy)
    ang = np.abs(np.degrees(np.arctan2(dy, dx)))
    total = float(power.sum())
    mid = (r >= 0.12) & (r <= 0.85)
    hif = float(power[r >= 0.28].sum() / total)
    axis = mid & ((ang <= 12) | (ang >= 168) | ((ang >= 78) & (ang <= 102)))
    ortho = float(power[axis].sum() / (power[mid].sum() + 1e-9))
    lbp = lbp_map(gray)
    lv = float(np.var(lbp))
    if hif < 0.08:
        tex = "SMTH"
    elif ortho >= 0.42:
        tex = "RECT"
    elif lv >= 4600.0 or hif >= 0.26:
        tex = "RGHT"
    else:
        tex = "MOD"
    return {"tex": tex, "ortho": round(ortho, 2), "hif": round(hif, 2), "lbp": lbp}


def analyze_geometry(bgr, gray):
    """line pattern, vanishing point, horizon row and the horizon TILT in degrees (renderer can fix it with rotate_deg = -tilt)"""
    h, w = gray.shape
    res = {"hz": None, "vp": None, "lp": "NONE", "tilt": 0.0}
    edges = cv2.Canny(gray, 55, 165)
    if int(edges.sum()) == 0:
        return res
    min_len = max(14, int(min(h, w) * 0.09))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=28, minLineLength=min_len, maxLineGap=8)

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    r0, r1 = max(2, int(h * 0.20)), min(h - 2, int(h * 0.78))
    step = max(2, (r1 - r0) // 24)
    best_y, best_s = None, -1e9
    for y in range(r0, max(r0 + 1, r1), step):
        top_m = lab[:y].mean(axis=(0, 1))
        bot_m = lab[y:].mean(axis=(0, 1))
        sc = float(np.linalg.norm(top_m - bot_m)) - 0.35 * float(gx[max(0, y - 2): min(h, y + 2)].mean())
        if sc > best_s:
            best_s, best_y = sc, y
    if best_y is not None and best_s > 18.0:
        res["hz"] = round(best_y / float(h), 2)
    if lines is None or len(lines) < 3:
        return res
    L = lines.reshape(-1, 4).astype(np.float64)
    n_h = n_v = n_dp = n_dn = 0
    diag = []
    tilts = []
    for x1, y1, x2, y2 in L:
        ang = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if ang > 90:
            ang -= 180
        elif ang < -90:
            ang += 180
        if abs(ang) <= 14:
            n_h += 1
            if abs(ang) <= 10 and math.hypot(x2 - x1, y2 - y1) >= 0.25 * w:
                tilts.append(ang)  # long almost-horizontal lines = horizon / table edge / building edge
        elif abs(ang) >= 76:
            n_v += 1
        else:
            if ang > 0:
                n_dp += 1
            else:
                n_dn += 1
            a, b = y1 - y2, x2 - x1
            c = x1 * y2 - x2 * y1
            nm = math.hypot(a, b) + 1e-9
            diag.append((a / nm, b / nm, c / nm))
    tot = len(L)
    if (n_h + n_v) / tot >= 0.68:
        res["lp"] = "GRID"
    elif n_dp >= 2 and n_dn >= 2:
        res["lp"] = "CONV"
    elif n_h >= max(2, n_v * 2):
        res["lp"] = "HORZ"
    else:
        res["lp"] = "MIX"
    if len(tilts) >= 2:
        res["tilt"] = round(float(np.median(tilts)), 1)
    if len(diag) >= 4:
        rng = np.random.default_rng(42)
        arr = np.array(diag, dtype=np.float64)
        n_d = len(arr)
        best, pt = 0, None
        for _ in range(min(60, n_d * (n_d - 1) // 2)):
            i, j = rng.choice(n_d, size=2, replace=False)
            l1, l2 = arr[i], arr[j]
            det = l1[0] * l2[1] - l2[0] * l1[1]
            if abs(det) < 0.12:
                continue
            px = (l1[1] * l2[2] - l2[1] * l1[2]) / det
            py = (l2[0] * l1[2] - l1[0] * l2[2]) / det
            if not (-0.25 * w <= px <= 1.25 * w and -0.25 * h <= py <= 1.25 * h):
                continue
            inl = int(np.sum(np.abs(arr[:, 0] * px + arr[:, 1] * py + arr[:, 2]) <= max(6.0, 0.04 * min(w, h))))
            if inl > best:
                best, pt = inl, (px, py)
        if pt is not None and best >= max(3, int(0.45 * n_d)):
            res["vp"] = (round(pt[0] / w, 2), round(pt[1] / h, 2))
    return res


def analyze_layout(bgr, lbp):
    """K-means (K=4) in Lab -> palette + top/mid/bottom layout, plus hue entropy (busy vs clean scene)"""
    small = cv2.resize(bgr, (80, 45), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    sh, sw = lab.shape[:2]
    sat_m = hsv[:, :, 1] >= 40
    hue_ent = 0.0
    if int(sat_m.sum()) > 40:
        hist = cv2.calcHist([hsv[:, :, 0][sat_m]], [0], None, [18], [0, 180]).flatten()
        p = hist / (hist.sum() + 1e-9)
        p = p[p > 0]
        hue_ent = round(float(-np.sum(p * np.log2(p)) / math.log2(18)), 2)
    if float(lab[:, :, 0].std()) < 1.0 and float(lab[:, :, 1].std()) < 1.0 and float(lab[:, :, 2].std()) < 1.0:
        col = color_name_lab(*[float(lab[:, :, i].mean()) for i in range(3)])
        return {"layout": f"M:{col}(100%)", "pal": f"{col}100", "hue_ent": 0.0}
    yy = np.repeat(np.linspace(0, 1, sh, dtype=np.float32)[:, None], sw, axis=1)
    pts = np.column_stack([lab[:, :, 0].ravel().astype(np.float32), lab[:, :, 1].ravel().astype(np.float32),
                           lab[:, :, 2].ravel().astype(np.float32), (yy * 28.0).ravel()])
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.5)
    _, labels, centers = cv2.kmeans(pts, 4, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    lab2d = labels.reshape(sh, sw)
    lbp_s = cv2.resize(lbp.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) if lbp is not None else None
    parts, pal = [], {}
    for k in range(4):
        mask = lab2d == k
        area = float(mask.mean())
        if area < 0.05:
            continue
        col = color_name_lab(centers[k, 0], centers[k, 1], centers[k, 2])
        pal[col] = pal.get(col, 0.0) + area
        if area < 0.08:
            continue
        yc = float(yy[mask].mean())
        zone = "T" if yc < 0.36 else ("B" if yc > 0.64 else "M")
        tx = "md"
        if lbp_s is not None:
            sd = float(np.std(lbp_s[mask]))
            tx = "sm" if sd < 38.0 else ("rg" if sd >= 58.0 else "md")
        parts.append((yc, f"{zone}:{col}/{tx}({int(round(area * 100))}%)"))
    parts.sort(key=lambda x: x[0])
    pal_s = "+".join(f"{c}{int(round(a * 100))}" for c, a in sorted(pal.items(), key=lambda x: -x[1])[:3])
    return {"layout": "+".join(p[1] for p in parts[:3]) or "FLAT", "pal": pal_s or "NA", "hue_ent": hue_ent}


def analyze_keyframe(bgr):
    """light, colour, structure, texture, geometry, layout of ONE good frame of a shot"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    h, w = gray.shape
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    mag = gx + gy
    zones = {"T": float(mag[: max(1, int(h * 0.22))].mean()), "B": float(mag[min(h - 1, int(h * 0.78)):].mean()),
             "L": float(mag[:, : max(1, int(w * 0.25))].mean()), "R": float(mag[:, min(w - 1, int(w * 0.75)):].mean())}
    safe = min(zones, key=zones.get)  # calmest edge = where a caption / title can sit
    thirds = [float(mag[:, : max(1, w // 3)].mean()), float(mag[:, w // 3: max(w // 3 + 1, 2 * w // 3)].mean()),
              float(mag[:, max(0, 2 * w // 3):].mean())]
    focus = "LCR"[int(np.argmax(thirds))]
    strong = mag > 55.0
    sn = int(strong.sum())
    busy = round(sn / float(gray.size), 3)
    if sn < int(0.01 * gray.size):
        ui = "L"
    else:
        axis = ((gx > 40) & (gy < 15)) | ((gy > 40) & (gx < 15))
        ratio = float(axis.sum()) / sn
        ui = "H" if ratio >= 0.42 else ("M" if ratio >= 0.24 else "L")
    hch, sch, vch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    colored = (sch >= 45) & (vch >= 35)
    cn = int(colored.sum())
    if cn < int(0.12 * hch.size):
        dom = "NEU"
    else:
        hv = hch[colored]
        bins = [("RED", int(((hv < 10) | (hv >= 165)).sum())), ("ORG", int(((hv >= 10) & (hv < 22)).sum())),
                ("YEL", int(((hv >= 22) & (hv < 35)).sum())), ("GRN", int(((hv >= 35) & (hv < 85)).sum())),
                ("CYN", int(((hv >= 85) & (hv < 100)).sum())), ("BLU", int(((hv >= 100) & (hv < 130)).sum())),
                ("PUR", int(((hv >= 130) & (hv < 165)).sum()))]
        bins.sort(key=lambda x: -x[1])
        ch = [n for n, c in bins[:2] if c / cn >= 0.18]
        dom = "/".join(ch) if ch else bins[0][0]
    th, by = max(1, int(h * 0.30)), min(h - 1, int(h * 0.70))
    tl, bl = float(gray[:th].mean()), float(gray[by:].mean())
    tbr = float(bgr[:th, :, 0].mean() - bgr[:th, :, 2].mean())
    bbr = float(bgr[by:, :, 0].mean() - bgr[by:, :, 2].mean())
    if (tl - bl) > 25 and (tbr - bbr) > 12:
        vs = "SKY"
    elif (tl - bl) > 35:
        vs = "TOPB"
    elif (bl - tl) > 35:
        vs = "BOTB"
    else:
        vs = "EV"
    skin = (ycrcb[:, :, 0] > 40) & (ycrcb[:, :, 1] >= 133) & (ycrcb[:, :, 1] <= 173) & (ycrcb[:, :, 2] >= 77) & (ycrcb[:, :, 2] <= 127)
    out = {"safe": safe, "focus": focus, "ui": ui, "busy": busy, "dom": dom, "vs": vs,
           "blown": round(float(np.mean(gray >= 245)), 2), "crushed": round(float(np.mean(gray <= 15)), 2),
           "skin": int(round(100.0 * float(skin.mean()))),
           "tex": "FLAT", "ortho": 0.0, "hif": 0.0, "hz": None, "vp": None, "lp": "NONE", "tilt": 0.0,
           "layout": "FLAT", "pal": "NA", "hue_ent": 0.0}
    tx = analyze_texture(gray)
    out.update({"tex": tx["tex"], "ortho": tx["ortho"], "hif": tx["hif"]})
    out.update(analyze_geometry(bgr, gray))
    out.update(analyze_layout(bgr, tx.get("lbp")))
    # subject guess without faces: where the image energy sits
    cx = float((mag.sum(axis=0) * np.arange(w)).sum() / (mag.sum() + 1e-9) / max(1, w - 1)) if mag.sum() > 0 else 0.5
    cy = float((mag.sum(axis=1) * np.arange(h)).sum() / (mag.sum() + 1e-9) / max(1, h - 1)) if mag.sum() > 0 else 0.5
    out["edge_cx"], out["edge_cy"] = round(cx, 2), round(cy, 2)
    return out


# ----------------------------------------------------------------------------------------------------------------
# optional keyframe ONNX tagger: on-screen text detection (PP-OCR det) + scene tagging (MobileNetV3-Small)
# runs ONLY once per shot keyframe inside close_shot()
# ----------------------------------------------------------------------------------------------------------------

_TAGGER = None

class KeyframeTagger:
    def __init__(self, base_dir):
        import onnxruntime as ort
        ort.disable_telemetry_events()
        base_dir = Path(base_dir)
        det_fp = base_dir / 'pp-ocrv6_tiny_det.onnx'
        cls_fp = base_dir / 'mobilenetv3_small.onnx'
        lbl_fp = base_dir / 'imagenet_classes.txt'
        for fp in (det_fp, cls_fp, lbl_fp):
            if not fp.exists():
                raise FileNotFoundError(f'Required model/label file not found: {fp}')
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.det = ort.InferenceSession(str(det_fp), so, providers=['CPUExecutionProvider'])
        self.cls = ort.InferenceSession(str(cls_fp), so, providers=['CPUExecutionProvider'])
        self.labels = [l.strip().lower().replace(' ', '_') for l in lbl_fp.read_text(encoding='utf-8').splitlines() if l.strip()]
        if not self.labels:
            raise ValueError(f'Label file is empty: {lbl_fp}')

    def tag(self, bgr):
        if bgr is None or bgr.size == 0:
            raise ValueError('Empty frame passed to KeyframeTagger.tag()')
        out = {}
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        im = cv2.resize(bgr, (320, 192))
        x = np.transpose((im[:, :, ::-1].astype(np.float32) / 255.0 - mean) / std, (2, 0, 1))[None, ...]
        mask = self.det.run(None, {self.det.get_inputs()[0].name: x})[0].squeeze() > 0.3
        if float(mask.mean()) >= 0.004:
            cy = float(np.where(mask)[0].mean()) / max(1, mask.shape[0])
            out['txt'] = 'top' if cy < 0.33 else ('bot' if cy > 0.66 else 'mid')
        from context25 import classify, PLACES
        probs = classify(self.cls, bgr)
        idx = int(probs.argmax())
        place = PLACES.get(self.labels[idx].replace('_',' '))
        if place and probs[idx] >= .80:
            out['scene'] = 'possible_' + place.replace(' ','_')
        return out

def tag_keyframe(bgr):
    if _TAGGER is None:
        raise RuntimeError('KeyframeTagger was not initialized.')
    return _TAGGER.tag(bgr)

# ----------------------------------------------------------------------------------------------------------------
# faces: YuNet if face_detection_yunet*.onnx sits next to this script, otherwise raises
# ----------------------------------------------------------------------------------------------------------------

class FaceFinder:
    def __init__(self, script_dir):
        cands = sorted(Path(script_dir).glob('face_detection_yunet*.onnx'))
        if not cands:
            raise RuntimeError(f'YuNet model not found in {script_dir}. Place face_detection_yunet*.onnx next to video_signal_sheet.py.')
        last_err = None
        for cand in cands:
            try:
                self.yunet = cv2.FaceDetectorYN.create(str(cand), '', (320, 180), score_threshold=0.65, nms_threshold=0.3, top_k=50)
                self.kind = 'yunet'
                return
            except Exception as e:
                last_err = e
        raise RuntimeError(f'Failed to load YuNet model: {last_err}')

    def detect(self, bgr, gray):
        h, w = gray.shape
        self.yunet.setInputSize((w, h))
        _, faces = self.yunet.detect(bgr)
        if faces is None or len(faces) == 0:
            return 0, np.nan, np.nan, np.nan
        f = max(faces, key=lambda r: r[2] * r[3])
        return int(len(faces)), float((f[0] + f[2] / 2) / w), float((f[1] + f[3] / 2) / h), float(f[3] / h)


# ----------------------------------------------------------------------------------------------------------------
# video scan: one ffmpeg pipe, per-frame numbers into arrays, shot boundaries, one best keyframe per shot
# ----------------------------------------------------------------------------------------------------------------

FRAME_KEYS = ["t", "luma", "cont", "sat", "warm", "sharp", "diff", "dx", "dy", "mag", "res", "zin", "zout", "par", "blobs",
              "spin", "mcx", "mcy", "fn", "fcx", "fcy", "fh", "local"]


def hsv_hist(hsv):
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(h, h, 0, 1, cv2.NORM_MINMAX)
    return h


def scan_video(path, meta, sample_fps, threshold, min_shot_s, max_shot_s, faces, quiet=False, visual=None):
    pw, ph = proc_size(meta["width"], meta["height"], 320)
    fw, fh = max(80, (pw // 4) * 2), max(46, (ph // 4) * 2)
    fbytes = pw * ph * 3
    dt_ms = int(round(1000.0 / sample_fps))
    face_every = 1 if sample_fps * meta["duration_s"] <= 7000 else 2
    if not quiet:
        print(f"[1/3] Video scan {pw}x{ph} @ {sample_fps:.2f} fps  faces={faces.kind}")

    vf=f"scale={pw}:{ph}:flags=bilinear,format=bgr24"
    cmd=["ffmpeg","-hide_banner","-nostdin","-nostats","-filter_threads","1"]
    if visual is not None:
        from frame_scan27 import FrameScan, Times
        visual.full=FrameScan(pw,ph)
        from action_map33 import Actions
        visual.actions=Actions(pw,ph)
        vf+=",settb=1/1000000,showinfo=checksum=0"
        cmd+=["-loglevel","info","-xerror"]
        print("V3.3 action analysis active. Every-frame C++ scan active. Shot analysis rate above is separate.")
    else:
        vf=f"fps={sample_fps:.8f},"+vf
        cmd+=["-loglevel","error"]
    cmd+=["-i",str(path),"-map","0:V:0","-vf",vf,"-an","-sn","-f","rawvideo","-pix_fmt","bgr24","-"]

    if visual is not None:
        cmd[-1:-1] = ["-fps_mode","passthrough"]

    rows = {k: [] for k in FRAME_KEYS}
    shots = []  # base shots: {start_i, end_i(excl), start_ms, cut, cont, kf}
    cur = None
    prev_gray = prev_small = prev_hist = None
    radial = None
    nan = np.nan

    def close_shot(end_i):
        s = cur
        s["end_i"] = end_i
        bgr = s.pop("best_bgr")
        s["kf"] = analyze_keyframe(bgr)
        s["kf"].update(tag_keyframe(bgr))
        s.pop("best_score", None)
        shots.append(s)

    total_est = max(1, int(sample_fps * meta["duration_s"]))
    with tempfile.TemporaryFile() as errf:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE if visual is not None else errf)
        stamps=Times(proc.stderr) if visual is not None else None
        next_probe=next_shot=0
        idx = 0
        frame_no = 0
        local_change = False
        try:
            while True:
                raw = read_exact(proc.stdout, fbytes)
                if not raw:break
                if len(raw)!=fbytes:raise RuntimeError("Partial decoded video frame")
                bgr = np.frombuffer(raw, dtype=np.uint8).reshape((ph, pw, 3))
                if visual is not None:
                    ts=stamps.next()
                    now=visual.full.push(bgr,ts)
                    visual.actions.push(now,bgr)
                    if not frame_no or ts>=next_probe:
                        visual.probe(bgr,now)
                        next_probe=round((int(ts*visual.fps/1e6)+1)*1e6/visual.fps)
                    frame_no+=1
                    if idx and ts<next_shot:continue
                    next_shot=round((int(ts*sample_fps/1e6)+1)*1e6/sample_fps)
                    local_change=visual.changed
                    visual.changed=False
                t_ms = now if visual is not None else int(round(idx * 1000.0 / sample_fps))
                if meta["duration_ms"] > 0:
                    t_ms = min(t_ms, max(0, meta["duration_ms"] - 1))
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
                hist = hsv_hist(hsv)
                luma = float(gray.mean())
                cont = float(gray.std())
                sat = float(hsv[:, :, 1].mean())
                bm, _, rm, _ = cv2.mean(bgr)
                warm = float((rm - bm) / 255.0)
                sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())
                small = cv2.resize(gray, (fw, fh), interpolation=cv2.INTER_AREA)

                row = dict.fromkeys(FRAME_KEYS, nan)
                row.update(t=t_ms, luma=luma, cont=cont, sat=sat, warm=warm, sharp=sharp)

                new_shot = False
                cut_score = 0.0
                is_cont = False
                if cur is None:
                    new_shot = True
                else:
                    diff = float(cv2.absdiff(gray, prev_gray).mean() / 255.0)
                    row["diff"] = diff
                    row["local"] = float(local_change)
                    corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                    hdist = max(0.0, min(1.0, 1.0 - corr)) if not math.isnan(corr) else 0.0
                    cut_score = 0.5 * hdist + 0.5 * min(1.0, diff * 2.2)
                    sdur = (t_ms - cur["start_ms"]) / 1000.0
                    hard = cut_score >= threshold and sdur >= min_shot_s
                    cont_split = (not hard) and max_shot_s > 0 and sdur >= max_shot_s
                    if hard or cont_split:
                        new_shot = True
                        is_cont = cont_split
                        if not hard:
                            cut_score = 0.0

                if visual is not None and getattr(visual,"motion",None) is not None:
                    visual.motion.update(bgr,t_ms,cut=new_shot and not is_cont)
                if new_shot:
                    if cur is not None:
                        close_shot(idx)
                    cur = {"start_i": idx, "start_ms": t_ms, "cut": round(cut_score, 2), "cont": is_cont,
                           "best_bgr": bgr.copy(), "best_score": sharp * (1.0 if 25.0 < luma < 240.0 else 0.25)}
                elif visual is not None and cv2.norm(prev_small,small,cv2.NORM_INF)==0:
                    # Identical flow inputs need no optical-flow solve.
                    row.update(dx=0.,dy=0.,mag=0.,res=0.,spin=0.,zin=0.,zout=0.,par=0.,blobs=0.)
                    sc = sharp * (1.0 if 25.0 < luma < 240.0 else 0.25)
                    if sc > cur["best_score"]:
                        cur["best_score"], cur["best_bgr"] = sc, bgr.copy()
                else:
                    flow = cv2.calcOpticalFlowFarneback(prev_small, small, None, 0.5, 2, 13, 2, 5, 1.1, 0)
                    fx, fy = flow[::2, ::2, 0], flow[::2, ::2, 1]
                    if radial is None or radial[0].shape != fx.shape:
                        sh, sw = fx.shape
                        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
                        ry, rx = yy - sh / 2.0, xx - sw / 2.0
                        rl = np.hypot(rx, ry)
                        ux = np.where(rl > 1e-3, rx / np.maximum(rl, 1e-3), 0.0)
                        uy = np.where(rl > 1e-3, ry / np.maximum(rl, 1e-3), 0.0)
                        mr = 0.16 * min(sh, sw)
                        my, mx = sh // 2, sw // 2
                        qm = [(rl > mr) & (yy < my) & (xx < mx), (rl > mr) & (yy < my) & (xx >= mx),
                              (rl > mr) & (yy >= my) & (xx < mx), (rl > mr) & (yy >= my) & (xx >= mx)]
                        radial = (ux, uy, qm, np.linspace(-1.0, 1.0, sh, dtype=np.float32), xx / max(1, sw - 1), yy / max(1, sh - 1))
                    ux, uy, qm, yrow, xnorm, ynorm = radial
                    mdx, mdy = float(np.median(fx)), float(np.median(fy))
                    rxf, ryf = fx - mdx, fy - mdy
                    resf = np.hypot(rxf, ryf)
                    tangent = ryf*ux-rxf*uy
                    row['spin'] = float(np.median(tangent))
                    rad = rxf * ux + ryf * uy
                    qv = [float(np.median(rad[m])) if np.any(m) else 0.0 for m in qm]
                    rowm = np.mean(np.hypot(fx, fy), axis=1)
                    par = float(np.corrcoef(yrow, rowm)[0, 1]) if float(np.std(rowm)) > 0.05 else 0.0
                    th_b = max(1.6, float(np.median(resf)) + 2.2 * float(np.std(resf)))
                    fg = (resf > th_b).astype(np.uint8)
                    nl, _, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
                    ma = max(6, int(0.012 * fg.size))
                    blobs = sum(1 for k in range(1, nl) if st[k, cv2.CC_STAT_AREA] >= ma)
                    wsum = float(resf.sum())
                    if wsum > 0.5 * resf.size * 0.25:  # enough residual motion to name a moving subject
                        row["mcx"] = float((resf * xnorm).sum() / wsum)
                        row["mcy"] = float((resf * ynorm).sum() / wsum)
                    row.update(dx=mdx, dy=mdy, mag=math.hypot(mdx, mdy), res=float(resf.mean()),
                               zin=1.0 if sum(1 for v in qv if v > 0.32) >= 3 else 0.0,
                               zout=1.0 if sum(1 for v in qv if v < -0.32) >= 3 else 0.0, par=par, blobs=float(blobs))
                    sc = sharp * (1.0 if 25.0 < luma < 240.0 else 0.25)
                    if sc > cur["best_score"]:
                        cur["best_score"], cur["best_bgr"] = sc, bgr.copy()

                if faces.kind != "off" and idx % face_every == 0:
                    n, cx, cy, hh = visual.detect(faces,bgr,gray,t_ms,new_shot) if visual else faces.detect(bgr, gray)
                    row["fn"] = float(n)
                    if n:
                        row.update(fcx=cx, fcy=cy, fh=hh)

                for k in FRAME_KEYS:
                    rows[k].append(row[k])
                prev_gray, prev_small, prev_hist = gray, small, hist
                idx += 1
                if not quiet and idx % 500 == 0:
                    print(f"      {min(99, int(100.0 * idx / total_est))}%  ({idx} frames, {len(shots)} shots)", end="\r")
        finally:
            if proc.stdout:
                proc.stdout.close()
            proc.wait()
        if stamps is not None:
            stamps.finish(proc.returncode)
            if not frame_no:raise RuntimeError("No decoded video frames")
            print(visual.full.summary(),flush=True)
        if proc.returncode not in (0, None):
            errf.seek(0)
            raise RuntimeError("FFmpeg could not decode the video:\n" + errf.read().decode("utf-8", errors="replace")[-1200:])
    if cur is not None:
        close_shot(idx)
    arrs = {k: np.asarray(v, dtype=np.float64) for k, v in rows.items()}
    if not shots:  # decoder produced nothing (very rare): one empty shot so the sheet still has a valid shape
        arrs = {k: np.asarray([0.0], dtype=np.float64) for k in FRAME_KEYS}
        arrs["t"] = np.asarray([0.0])
        for k in FRAME_KEYS[6:]:
            arrs[k][:] = nan
        shots = [{"start_i": 0, "end_i": 1, "start_ms": 0, "cut": 0.0, "cont": False, "kf": analyze_keyframe(np.zeros((ph, pw, 3), np.uint8))}]
    for i, s in enumerate(shots):
        s["start_ms"] = int(arrs["t"][s["start_i"]]) if s["start_i"] < len(arrs["t"]) else s["start_ms"]
        s["end_ms"] = int(arrs["t"][s["end_i"]]) if s["end_i"] < len(arrs["t"]) else int(meta["duration_ms"] or (arrs["t"][-1] + dt_ms))
    shots[0]["start_ms"] = 0
    shots[-1]["end_ms"] = int(meta["duration_ms"] or shots[-1]["end_ms"])
    for i in range(len(shots) - 1):  # contiguous: no gaps between shots
        shots[i]["end_ms"] = shots[i + 1]["start_ms"]
    for s in shots:
        s["end_ms"] = max(s["end_ms"], s["start_ms"] + 1)
    return arrs, shots, dt_ms


# ----------------------------------------------------------------------------------------------------------------
# audio: loudness / spectrum / silence / hits / tempo, 50 ms steps
# ----------------------------------------------------------------------------------------------------------------

def scan_audio(path, has_audio, quiet=False, step_s=0.05, sr=16000):
    if not has_audio:
        if not quiet:
            print("[2/3] No audio track.")
        return None
    if not quiet:
        print("[2/3] Audio analysis (loudness, spectrum, silence, hits, tempo)...")
    n = int(sr * step_s)
    n_fft = 1024
    win = np.hanning(n).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    lowm, voxm, him = freqs < 250.0, (freqs >= 300.0) & (freqs <= 3400.0), freqs >= 4000.0
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-i", str(path), "-vn", "-sn", "-dn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"]
    db, cen, flat, low, vox, hi, flux = [], [], [], [], [], [], []
    prev = None
    with tempfile.TemporaryFile() as errf:
        t0 = time.monotonic()
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errf)
        try:
            while True:
                raw = read_exact(proc.stdout, n * 2)
                if len(raw) < 64:
                    break
                x = np.frombuffer(raw[: len(raw) // 2 * 2], dtype=np.int16).astype(np.float32) / 32768.0
                if len(x) < n:
                    pad = np.zeros(n, dtype=np.float32)
                    pad[: len(x)] = x
                    x = pad
                rms = float(np.sqrt(np.mean(x * x) + 1e-12))
                db.append(20.0 * math.log10(max(rms, 1e-6)))
                mag = np.abs(np.fft.rfft(x * win, n=n_fft)).astype(np.float32)
                pw = mag * mag + 1e-12
                ps = float(pw.sum())
                cen.append(float((freqs * mag).sum() / (mag.sum() + 1e-9)))
                gm = float(np.exp(np.mean(np.log(mag + 1e-9))))
                flat.append(max(0.0, min(1.0, gm / float(mag.mean() + 1e-9))))
                low.append(float(pw[lowm].sum() / ps))
                vox.append(float(pw[voxm].sum() / ps))
                hi.append(float(pw[him].sum() / ps))
                lm = np.log1p(mag * 40.0)
                flux.append(0.0 if prev is None else float(np.maximum(lm - prev, 0.0).mean()))
                prev = lm
                if not quiet and len(db) % 1200 == 0:
                    print(f"      audio {len(db) * step_s:.0f}s read, {time.monotonic() - t0:.1f}s elapsed", flush=True)
        finally:
            if proc.stdout:
                proc.stdout.close()
            proc.wait()
    if not db:
        return None
    A = {k: np.asarray(v, dtype=np.float32) for k, v in dict(db=db, cen=cen, flat=flat, low=low, vox=vox, hi=hi, flux=flux).items()}
    A["step_ms"] = int(round(step_s * 1000))
    p90 = float(np.percentile(A["db"], 90))
    A["median_db"] = float(np.median(A["db"]))
    A["p90_db"] = p90
    A["sil_th"] = float(max(-55.0, min(-30.0, p90 - 26.0)))
    A["dead"] = bool(p90 < -60.0)  # whole track is digital silence
    fl = A["flux"]
    on_t, on_s = [], []
    last = -10
    for i in range(1, len(fl) - 1):
        if A["db"][i] < A["sil_th"] or not (fl[i] >= fl[i - 1] and fl[i] >= fl[i + 1]):
            continue
        seg = fl[max(0, i - 30): i + 31]
        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med))) + 1e-4
        if fl[i] > max(0.18, med + 2.8 * mad) and (i - last) >= 6:
            on_t.append(i * A["step_ms"])
            on_s.append(float(fl[i] - med))
            last = i
    A["on_t"], A["on_s"] = on_t, on_s
    if not quiet:
        print(f"      tempo... {time.monotonic() - t0:.1f}s", flush=True)
    A["tempo"] = estimate_tempo(fl, A["step_ms"], A["db"], A["sil_th"])
    if not quiet:
        print(f"      audio done {time.monotonic() - t0:.1f}s", flush=True)
    return A


def estimate_tempo(flux, step_ms, db, sil_th):
    """comb-filter tempo estimate on the onset envelope -> {bpm, conf, beat0_ms} or None"""
    active = db >= sil_th
    if len(flux) < 200 or float(active.mean()) < 0.2:
        return None
    env = np.maximum(flux - np.median(flux), 0.0).astype(np.float64)
    if float(env.max()) <= 0:
        return None
    env = env / env.max()
    n = len(env)
    best, best_bpm, scores = -1.0, 0.0, []
    for bpm in np.arange(60.0, 180.5, 0.5):
        p = 60000.0 / bpm / step_ms
        pos = np.arange(0.0, n - 1, p)
        sc = float(np.interp(pos, np.arange(n), env).mean())
        scores.append(sc)
        if sc > best:
            best, best_bpm = sc, float(bpm)
    sc_arr = np.asarray(scores)
    conf = (best - float(np.median(sc_arr))) / (best + 1e-9)
    if conf < 0.35:
        return None
    p = 60000.0 / best_bpm / step_ms
    bo, bs = 0, -1.0
    for off in np.arange(0.0, p, max(0.25, p / 24.0)):
        v = float(np.interp(np.arange(off, n - 1, p), np.arange(n), env).sum())
        if v > bs:
            bs, bo = v, off
    return {"bpm": round(best_bpm, 1), "conf": round(conf, 2), "beat0_ms": int(round(bo * step_ms))}


def seg_audio(A, s_ms, e_ms):
    """audio summary for [s_ms, e_ms)"""
    if A is None:
        return {"type": "NONE"}
    st = A["step_ms"]
    n = len(A["db"])
    i0 = max(0, int(s_ms // st))
    i1 = min(n, max(i0 + 1, int(math.ceil(e_ms / st))))
    d = A["db"][i0:i1]
    if len(d) == 0:
        return {"type": "NONE"}
    if A["dead"]:
        return {"type": "DEAD", "mean_db": -99, "peak_db": -99, "silent_pct": 100, "cent": 0, "hits": []}
    sil = A["sil_th"]
    mean_db, peak_db, std_db = float(d.mean()), float(d.max()), float(d.std())
    sil_pct = int(round(100.0 * float((d < sil).mean())))
    act = d >= sil
    if act.any():
        sl = slice(i0, i1)
        cent = float(A["cen"][sl][act].mean())
        fl = float(A["flat"][sl][act].mean())
        lo = float(A["low"][sl][act].mean())
        vx = float(A["vox"][sl][act].mean())
        hi = float(A["hi"][sl][act].mean())
    else:
        cent = fl = lo = vx = hi = 0.0
    if sil_pct >= 80:
        typ = "QUIET"
    elif fl < 0.14 and std_db < 7.5:
        typ = "MUS"
    elif lo > 0.58 and cent < 650.0:
        typ = "WIND"
    elif fl > 0.30 and hi > 0.22:
        typ = "NOISE"
    elif vx > 0.48 and std_db >= 3.5:
        typ = "VOX"
    else:
        typ = "AMB"
    hits = sorted([(t, s) for t, s in zip(A["on_t"], A["on_s"]) if s_ms <= t < e_ms], key=lambda x: -x[1])[:4]
    return {"type": typ, "mean_db": int(round(mean_db)), "peak_db": int(round(peak_db)), "silent_pct": sil_pct,
            "cent": int(round(cent)), "hits": sorted(t for t, _ in hits)}


def silence_ranges(A, min_ms):
    """[(start_ms, end_ms)] where the track is below the silence threshold for >= min_ms"""
    if A is None:
        return []
    st = A["step_ms"]
    quiet = (A["db"] < A["sil_th"]).astype(np.int8)
    out = []
    i, n = 0, len(quiet)
    while i < n:
        if quiet[i]:
            j = i
            while j < n and quiet[j]:
                j += 1
            if (j - i) * st >= min_ms:
                out.append((i * st, j * st))
            i = j
        else:
            i += 1
    return out


# ----------------------------------------------------------------------------------------------------------------
# music: optional song -> one "# MUSIC" block (<= 10 KB) so the AI can set music volume / swells / start point from real numbers
# ----------------------------------------------------------------------------------------------------------------

MUSIC_MAX_KB = 10.0


def _runs(labels):
    runs, s0 = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[s0]:
            runs.append([int(labels[s0]), s0, i])
            s0 = i
    return runs


def _merge_runs(labels, min_len, max_runs):
    """join too-short / surplus runs into their longer neighbour -> [[label, i0, i1], ...]"""
    runs = _runs(labels)
    while True:
        short = [(r[2] - r[1], k) for k, r in enumerate(runs) if (r[2] - r[1]) < min_len]
        if (not short or len(runs) <= 1) and len(runs) <= max_runs:
            break
        k = min(short)[1] if (short and len(runs) > 1) else min((r[2] - r[1], j) for j, r in enumerate(runs))[1]
        cand = [j for j in (k - 1, k + 1) if 0 <= j < len(runs)]
        j = max(cand, key=lambda q: runs[q][2] - runs[q][1])
        lo, hi = min(j, k), max(j, k)
        runs[lo] = [runs[j][0], runs[lo][1], runs[hi][2]]
        del runs[hi]
        q = 0
        while q < len(runs) - 1:
            if runs[q][0] == runs[q + 1][0]:
                runs[q][2] = runs[q + 1][2]
                del runs[q + 1]
            else:
                q += 1
    return runs


def scan_music(path, video_meta, vA, quiet=False):
    """-> '# MUSIC ...' text block (never more than MUSIC_MAX_KB) or raises when the file cannot be used."""
    try:
        mi = probe_audio(path)
        A = scan_audio(path, True, quiet=True)
    except Exception as e:
        raise RuntimeError(f"Music file could not be loaded: {e}") from e
    if A is None:
        raise ValueError(f"Music file decoded no audio samples: {path}")
    if not quiet:
        print(f"[music] {Path(path).name}")
    st = A["step_ms"]
    db = A["db"].astype(np.float64)
    dur_ms = int(max(mi["duration_ms"], len(db) * st))
    name = Path(path).name
    tag = (f" | {mi['artist']} - {mi['title']}" if mi["artist"] or mi["title"] else "")
    L = [f"# MUSIC (optional background track, analysed on its own; every ms below is a position in the SONG, not the video)",
         f"FILE: {name} | duration={dur_ms}ms ({fmt_clock(dur_ms, False)}) | {mi['codec']} {mi['sample_rate']}Hz{tag}",
         f"USE: plan.global.background_music = {{\"path\": \"{name}\", ...}}. start_ms = where in the SONG to begin. "
         f"volume_curve t_ms = time in the OUTPUT video (after your cuts).",
         f"SCORE THE WHOLE VIDEO: use background_music.segments (see HOW TO ANSWER) so the song follows the scenes from the first to the last second of the video. "
         f"The song may be shorter than the video: re-use / repeat song regions, jump to another section when scene, mood or energy changes, hard-cut or crossfade as the picture needs. "
         f"Do not score only the opening and let the rest repeat blindly."]
    if A["dead"]:
        L.append("AUDIO: the song is digital silence. Do not use it.")
        return "\n".join(L) + "\n"

    act = db >= A["sil_th"]
    p10a = float(np.percentile(db[act], 10)) if act.any() else float(db.min())
    p90, p98 = float(np.percentile(db, 90)), float(np.percentile(db, 98))
    cen = float(A["cen"][act].mean()) if act.any() else 0.0
    flat = float(A["flat"][act].mean()) if act.any() else 0.0
    lo_b, vx_b, hi_b = (float(A[k][act].mean()) if act.any() else 0.0 for k in ("low", "vox", "hi"))
    dr = p90 - p10a
    bright = "bright" if cen > 2600 else ("dark" if cen < 1300 else "balanced")
    tonal = "tonal" if flat < 0.14 else ("noisy" if flat > 0.30 else "mixed")
    L.append(f"LEVEL: mean={db.mean():.0f}dB p90={p90:.0f}dB peak={p98:.0f}dB dynamic_range={dr:.0f}dB ({'steady' if dr < 6 else 'moderate' if dr < 12 else 'very dynamic'})")
    L.append(f"TONE: centroid={cen:.0f}Hz ({bright}) flatness={flat:.2f} ({tonal}) bands: bass={lo_b:.2f} speech-range={vx_b:.2f} treble={hi_b:.2f}"
             f" (high speech-range = competes with talking: keep volume low / duck)")
    tp = A.get("tempo")
    period = 60000.0 / tp["bpm"] if tp else 0.0
    if tp:
        L.append(f"TEMPO: ~{tp['bpm']}bpm conf={tp['conf']} beat0={tp['beat0_ms']}ms (beat n = beat0 + n*{period:.0f}ms, bar of 4 = {period * 4:.0f}ms; start_ms on a beat keeps the groove)")
    else:
        L.append("TEMPO: no steady beat found (ambient / free time): fades work better than beat cuts.")

    def snap(t):
        if not tp:
            return int(t)
        return int(max(0, round(tp["beat0_ms"] + round((t - tp["beat0_ms"]) / period) * period)))

    # profile: 1 char per bucket, loudest dB in the bucket
    bucket_ms = 2000 if dur_ms <= 300000 else (5000 if dur_ms <= 1800000 else 15000)
    per = max(1, bucket_ms // st)
    nb = int(math.ceil(len(db) / per))
    loud = np.array([float(db[b * per:(b + 1) * per].max()) for b in range(nb)])
    lo_r, hi_r = float(np.nanpercentile(loud, 5)), float(np.nanpercentile(loud, 98))
    row = ramp(loud)
    L.append(f"PROFILE (1 char = {bucket_ms / 1000:g}s, ' .:-=+*#%@' = {lo_r:.0f}dB..{hi_r:.0f}dB):")
    for i in range(0, len(row), 60):
        L.append(f"  {fmt_clock(i * bucket_ms, False):>8}| {row[i:i + 60]}")

    # sections: quiet / mid / loud runs from 1 s loudness, smoothed over 3 s
    n1 = max(1, int(1000 // st))
    m = len(db) // n1
    sec = db[:m * n1].reshape(m, n1).mean(axis=1) if m >= 1 else np.array([float(db.mean())])
    if len(sec) >= 3:
        padded = np.pad(sec, 1, mode="edge")
        sec = np.convolve(padded, np.ones(3) / 3.0, mode="valid")
    sa = sec[sec >= A["sil_th"]]
    if sa.size < 4:
        sa = sec
    q1, q2 = np.percentile(sa, [33, 67])
    labels = np.where(sec < q1, 0, np.where(sec < q2, 1, 2))
    steady = (float(np.percentile(sa, 90)) - float(np.percentile(sa, 10))) < 4.0
    if steady:
        labels[:] = 1
    runs = _merge_runs(labels, 4, 40)
    names = {0: "quiet", 1: "mid", 2: "LOUD"}
    secs = []
    for k, (lab, i0, i1) in enumerate(runs):
        s_ms = i0 * 1000
        e_ms = dur_ms if k == len(runs) - 1 else i1 * 1000
        nm = names[lab]
        if steady:
            nm = "steady"
        elif k == 0 and lab == 0:
            nm = "intro-quiet"
        elif k == len(runs) - 1 and lab == 0 and len(runs) > 1:
            nm = "outro-quiet"
        secs.append(f"{s_ms}-{e_ms} {nm} {float(sec[i0:i1].mean()):.0f}dB")
    L.append(f"SECTIONS({len(secs)}): " + " | ".join(secs))
    if tp and len(runs) > 1:
        L.append("SECTION_STARTS_ON_BEAT: " + " ".join(str(snap(r[1] * 1000)) for r in runs[1:]))
    # loudest 10 s window = the "drop" / chorus, a good place to land the hook
    w = min(len(sec), 10)
    if len(sec) >= 14 and not steady:
        cs = np.convolve(sec, np.ones(w) / w, mode="valid")
        bi = int(np.argmax(cs))
        L.append(f"PEAK_WINDOW(10s): {snap(bi * 1000)}-{snap(bi * 1000) + 10000} (loudest part; start_ms here puts the energy early)")
    gaps = silence_ranges(A, 500)
    if gaps:
        L.append(f"GAPS(>=500ms, {len(gaps)}): " + " ".join(f"{a}-{b}" for a, b in gaps[:10]))
    if A["on_t"]:
        k = int(min(40, max(8, dur_ms / 8000)))
        idx = sorted(range(len(A["on_t"])), key=lambda i: -A["on_s"][i])[:k]
        L.append(f"HIT({len(idx)} strongest): " + " ".join(str(A["on_t"][i]) for i in sorted(idx)))

    # volume help: how loud the song is next to the video's own sound
    if video_meta["duration_ms"] > 0:
        vd, sd = video_meta["duration_ms"], dur_ms
        L.append("FIT: " + (f"song is {fmt_clock(sd - vd, False)} longer than the video: it can play through, but still pick song regions per scene with segments."
                            if sd >= vd else
                            f"song is {fmt_clock(vd - sd, False)} shorter than the video (video is {vd / max(1, sd):.1f}x the song): it must be re-used "
                            f"~{int(math.ceil(vd / max(1, sd)))} times. Build segments that cover the video's WHOLE length; for each scene / mood change pick a fitting song region "
                            f"(quiet region for calm or dialogue, LOUD region for action, PEAK_WINDOW for big moments) instead of repeating one stretch."))
        if tp:
            L.append(f"LOOP_POINTS: a repeated song_start_ms..song_end_ms region loops cleanly when it is whole bars (1 bar = {period * 4:.0f}ms, 2 bars = {period * 8:.0f}ms, 4 bars = {period * 16:.0f}ms) and starts on a beat (beat n = {tp['beat0_ms']} + n*{period:.0f}ms). "
                     f"SECTION_STARTS_ON_BEAT above are good song_start_ms values.")
    if vA is not None and not vA["dead"]:
        def vol(gap):
            return float(min(2.0, max(0.01, 10.0 ** ((vA["p90_db"] - gap - p90) / 20.0))))
        L.append(f"VOLUME_HELP (video sound p90={vA['p90_db']:.0f}dB, song p90={p90:.0f}dB): "
                 f"equal={vol(0):.2f} | bed -12dB={vol(12):.2f} | bed -18dB={vol(18):.2f} | quiet bed -24dB={vol(24):.2f} "
                 f"(use as plan volume; with duck:true it dips further under speech). Talking video: -18dB or lower. Silent b-roll: up to -6dB.")
    else:
        L.append("VOLUME_HELP: the video has no usable sound, the song is the only audio: volume 0.8-1.0.")
    txt = "\n".join(L) + "\n"
    cap = int(MUSIC_MAX_KB * 1024)
    if blen(txt) > cap:
        txt = trim_utf8(txt, cap - 4) + "\n"
    return txt


# ----------------------------------------------------------------------------------------------------------------
# per-shot aggregation (recomputed from the frame arrays whenever shots are merged -> merged shots stay truthful)
# ----------------------------------------------------------------------------------------------------------------

def quant3(v, lo, hi):
    return "L" if v < lo else ("M" if v < hi else "H")


def aggregate(arrs, i0, i1, sample_fps, face_ok):
    sl = slice(i0, max(i0 + 1, i1))
    g = {k: arrs[k][sl] for k in FRAME_KEYS}
    T = g["t"]
    out = {
        "luma": nmean(g["luma"]), "cont": nmean(g["cont"]), "sat": nmean(g["sat"]), "warm": nmean(g["warm"]), "sharp": nmean(g["sharp"]),
        "freeze": float(np.mean(g["diff"][~np.isnan(g["diff"])] < 0.004)) if np.any(~np.isnan(g["diff"])) else 0.0,
    }
    out["local_changes"]=int(np.count_nonzero(g["local"]>0))
    # brightness trend inside the shot (fade in / fade out)
    lu = g["luma"]
    out["fade"] = ""
    if len(lu) >= 4:
        k = max(1, len(lu) // 5)
        a, b = float(lu[:k].mean()), float(lu[-k:].mean())
        if b - a > 30:
            out["fade"] = "IN"
        elif a - b > 30:
            out["fade"] = "OUT"
    have_flow = np.any(~np.isnan(g["dx"]))
    if have_flow:
        dx, dy, mag, res = g["dx"][~np.isnan(g["dx"])], g["dy"][~np.isnan(g["dy"])], g["mag"][~np.isnan(g["mag"])], g["res"][~np.isnan(g["res"])]
        mdx, mdy = float(np.median(dx)), float(np.median(dy))
        gm, rm = float(mag.mean()), float(res.mean())
        jerk = float(np.mean(np.hypot(np.diff(dx), np.diff(dy)))) if len(dx) >= 2 else 0.0
        stab = 1.0 / (1.0 + jerk * 0.45)
        zin, zout = nmean(g["zin"]), nmean(g["zout"])
        foe = "OUT" if zin >= 0.35 else ("IN" if zout >= 0.35 else "N")
        if zin >= 0.45 and gm < 2.2:
            cam = "EXPANDING"
        elif zout >= 0.45 and gm < 2.2:
            cam = "CONTRACTING"
        elif gm < 0.45:
            cam = "STAT+ACT" if rm >= 0.65 else "STATIC"
        elif abs(mdx) >= abs(mdy) * 1.15:
            cam = "PAN_R" if mdx < -0.5 else ("PAN_L" if mdx > 0.5 else "HANDHELD")
        elif abs(mdy) > abs(mdx) * 1.15:
            cam = "TILT_D" if mdy < -0.5 else ("TILT_U" if mdy > 0.5 else "HANDHELD")
        else:
            cam = "HANDHELD"
        tot = (np.nan_to_num(g["mag"]) + np.nan_to_num(g["res"]))
        pk = int(np.argmax(tot))
        peak_ms = int(T[min(pk, len(T) - 1)])
        if len(tot) >= 3:
            curve = "".join(quant3(float(c.mean()), 0.75, 2.0) for c in np.array_split(tot, 3))
        else:
            curve = quant3(float(tot.mean()), 0.75, 2.0)
        act = "L" if rm < 0.45 else ("M" if rm < 1.10 else "H")
        par = nmean(g["par"])
        blobs = int(round(nmed(g["blobs"])))
        # camera signature: rhythmic vertical bounce = walking, crest factor = shock
        crest = float(mag.max() / (gm + 1e-4)) if gm > 0.1 else 0.0
        sig, peak_hz = None, 0.0
        if len(dy) >= 6 and float(np.std(dy)) > 0.08:
            d0 = dy - dy.mean()
            sp = np.abs(np.fft.rfft(d0 * np.hanning(len(d0))))
            fr = np.fft.rfftfreq(len(d0), d=1.0 / max(0.5, sample_fps))
            sp[0] = 0.0
            pi = int(np.argmax(sp))
            peak_hz = float(fr[pi])
            dom = float(sp[pi] / (sp.mean() + 1e-6))
        else:
            dom = 0.0
        if crest >= 3.2 and float(mag.max()) >= 1.6:
            sig = "SHOCK"
        elif gm < 0.42:
            sig = "STAT"
        elif dom >= 2.2 and 0.6 <= peak_hz <= 2.4:
            sig = "PERIODIC"
        elif par >= 0.45 and foe == "OUT":
            sig = "PARALLAX"
        elif cam in ("PAN_L", "PAN_R"):
            sig = "PAN"
        elif cam in ("EXPANDING", "CONTRACTING"):
            sig = "RADIAL"
        elif float(np.std(mag)) < 0.65:
            sig = "SMTH"
        else:
            sig = "HND"
        out.update(cam=cam, cam_speed=gm, stab=stab, curve=curve, act=act, peak_ms=peak_ms, par=par, foe=foe, blobs=blobs,
                   sig=sig, peak_hz=peak_hz, crest=crest)
    else:
        out.update(cam="STILL", cam_speed=0.0, stab=1.0, curve="L", act="L", peak_ms=int(T[0]), par=0.0, foe="N", blobs=0,
                   sig="STAT", peak_hz=0.0, crest=0.0)
    # faces
    fn = g["fn"]
    seen = fn[~np.isnan(fn)]
    if face_ok and seen.size:
        has = seen > 0
        out["face_pct"] = int(round(100.0 * float(has.mean())))
        out["face_n"] = int(round(float(np.median(seen[has])))) if has.any() else 0
        out["face_cx"], out["face_cy"], out["face_h"] = nmed(g["fcx"], np.nan), nmed(g["fcy"], np.nan), nmed(g["fh"], np.nan)
    else:
        out["face_pct"], out["face_n"] = 0, 0
        out["face_cx"] = out["face_cy"] = out["face_h"] = np.nan
    out["mcx"], out["mcy"] = nmed(g["mcx"], np.nan), nmed(g["mcy"], np.nan)
    return out


def label_shot(s, med_sharp, p25, p75):
    """numeric -> short codes + flags (identical rules for base shots and merged shots)"""
    a = s["agg"]
    L = {}
    if a["luma"] < 16 and a["cont"] < 12:
        L["bright"] = "BLK"
    elif a["luma"] < 55:
        L["bright"] = "DRK"
    elif a["luma"] > 185:
        L["bright"] = "BRT"
    else:
        L["bright"] = "MID"
    L["cont"] = "L" if a["cont"] < 32 else ("H" if a["cont"] >= 58 else "M")
    L["sat"] = "L" if a["sat"] < 45 else ("H" if a["sat"] >= 105 else "M")
    L["tone"] = "W" if a["warm"] > 0.055 else ("C" if a["warm"] < -0.055 else "N")
    if a["cont"] < 6.0:
        L["sharp"] = "-"  # flat / blank picture: sharpness has no meaning
    elif a["sharp"] < 35.0 and a["cont"] > 18.0:
        L["sharp"] = "L"
    elif a["sharp"] < p25 and a["sharp"] < med_sharp * 0.72:
        L["sharp"] = "L"
    elif a["sharp"] >= p75:
        L["sharp"] = "H"
    else:
        L["sharp"] = "M"
    kf = s["kf"]
    fl = []
    if L["bright"] in ("BLK", "DRK"):
        fl.append(L["bright"])
    if kf["blown"] >= 0.14:
        fl.append("BLWN")
    if kf["crushed"] >= 0.28 and L["bright"] != "BLK":
        fl.append("CRSH")
    if a["freeze"] >= 0.80 and not a.get("local_changes",0):
        fl.append("FRZ")
    if L["sharp"] == "L" and L["bright"] != "BLK":
        fl.append("BLUR")
    if a["stab"] < 0.48 and a["cam_speed"] > 0.70:
        fl.append("SHK")
    if a["fade"]:
        fl.append("FD" + a["fade"])
    L["flags"] = fl
    return L


def subject_xy(a, kf):
    """best guess where the subject is: face > moving thing > image energy. -> (x, y, source)"""
    if not math.isnan(a["face_cx"]) and a["face_pct"] >= 30:
        return a["face_cx"], a["face_cy"], "face"
    if not math.isnan(a["mcx"]):
        return a["mcx"], a["mcy"], "motion"
    return kf.get("edge_cx", 0.5), kf.get("edge_cy", 0.5), "edge"


# ----------------------------------------------------------------------------------------------------------------
# transcript -> shots, pacing
# ----------------------------------------------------------------------------------------------------------------

def norm_text(t):
    return " ".join(t.lower().strip(" .,!?;:|\"'").split())


def count_words(t):
    return len(t.split())


def speech_for(shot, items, mode):
    """segments whose midpoint lies in the shot"""
    sp = [it for it in items if shot["start_ms"] <= (it["s"] + it["e"]) // 2 < shot["end_ms"]]
    if mode == "full":
        return sp
    out, prev = [], None
    for it in sp:
        if it["e"] - it["s"] < 20:
            continue
        n = norm_text(it["text"])
        if not n or n == prev:
            continue
        if mode == "clean" and n in FILLER:
            continue
        out.append(it)
        prev = n
    return out


# ----------------------------------------------------------------------------------------------------------------
# sheet text
# ----------------------------------------------------------------------------------------------------------------

LEGEND = (
    "# LEGEND\n"
    "Shot line: Sxxx|m:ss.s-m:ss.s|ms0-ms1|cut=<strength 0-1>[,F=flags]|cam=<move>,st=<steadiness 0-1>,act=<subject motion L/M/H>,mc=<motion start/mid/end>\n"
    "  |look=<BLK/DRK/MID/BRT>/l<luma 0-255> c<contrast> s<saturation> t<W warm/C cool/N> sh<sharpness> tx=<SMTH/RECT/RGHT/MOD/FLAT> v=<SKY/TOPB/BOTB/EV> ui=<screen-UI amount> sk=<skin%> fc=<busiest third L/C/R> [sc=<scene tags>] [txt=<top/mid/bot on-screen text>]\n"
    "  |G=lp:<GRID/CONV/HORZ/MIX/NONE>,hz=<horizon 0=top..1=bottom>,vp=(x,y),tilt=<deg, fix with rotate_deg = -tilt>\n"
    "  |D=p<parallax>,foe=<OUT=expansion/IN=contraction/N, travel or zoom ambiguous>,b<moving blobs>|SIG=<PERIODIC/PARALLAX/SHOCK/PAN/RADIAL/SMTH/HND/STAT>|PAL=<top colours %>|LAY=<zone:colour/texture(area%)>\n"
    "  |SUBJ=x,y,<face/motion/edge> (0..1, use as crop.x / zoom.x) |FC=<faces>@x,y,h%|A=<VOX/MUS/WIND/NOISE/AMB/QUIET/DEAD> (audio estimate, AMB may contain speech),<dB>,pk,sil<silent%>,h=<audio hit times>|WPM=<words/min>\n"
    "  '  Tms0-ms1 text' lines = what is said inside that shot (ms of the original video). Sentences with only a short pause between them are joined into ONE line, so every line boundary is a real pause = safe cut point. '...' = long speech cut short to fit, '~N more lines omitted' = lines dropped to fit (the time range is still covered).\n"
    "Flags: BLK black, DRK dark, BLWN blown highlights, CRSH crushed blacks, FRZ frozen picture, BLUR soft, SHK shaky, FDIN/FDOUT fade in/out.\n"
    "EVENTS: SIL=silent ranges (safe cut points) | PAUSE=speech gaps | HIT=sharp audio onsets | PEAK=loudest moments | MOT=motion peaks | FACE=ranges with a face.\n"
    "OVERVIEW rows: one character per time bucket, ' .:-=+*#%@' = low..high.\n"
)


def ramp(vals, chars=" .:-=+*#%@"):
    v = np.asarray(vals, dtype=np.float64)
    if v.size == 0:
        return ""
    lo, hi = float(np.nanpercentile(v, 5)), float(np.nanpercentile(v, 98))
    if hi - lo < 1e-9:
        return chars[1] * len(v) if hi > 0 else chars[0] * len(v)
    q = np.clip((v - lo) / (hi - lo), 0.0, 0.9999)
    q = np.nan_to_num(q)
    return "".join(chars[int(x * len(chars))] for x in q)


def build_overview(meta, arrs, A, speech, bucket_ms):
    dur = max(1, meta["duration_ms"])
    nb = int(math.ceil(dur / bucket_ms))
    loud = np.full(nb, np.nan)
    mot = np.full(nb, np.nan)
    spk = np.zeros(nb)
    if A is not None and not A["dead"]:
        st = A["step_ms"]
        per = max(1, bucket_ms // st)
        for b in range(nb):
            seg = A["db"][b * per:(b + 1) * per]
            if len(seg):
                loud[b] = float(seg.max())
    t = arrs["t"]
    m = np.nan_to_num(arrs["mag"]) + np.nan_to_num(arrs["res"])
    bi = np.minimum((t // bucket_ms).astype(int), nb - 1)
    for b in range(nb):
        sel = m[bi == b]
        if sel.size:
            mot[b] = float(sel.mean())
    for it in speech:
        for b in range(int(it["s"] // bucket_ms), min(nb, int(it["e"] // bucket_ms) + 1)):
            spk[b] = 1.0
    rows = []
    per_line = 60
    r_loud, r_mot = ramp(np.nan_to_num(loud, nan=np.nanmin(loud) if np.any(~np.isnan(loud)) else 0)), ramp(np.nan_to_num(mot))
    r_spk = "".join("S" if x else "." for x in spk)
    for name, row in (("LOUD", r_loud if A is not None else "(no audio)"), ("MOTION", r_mot), ("SPEECH", r_spk if speech else "(no transcript)")):
        if row.startswith("("):
            rows.append(f"{name}: {row}")
            continue
        for i in range(0, len(row), per_line):
            rows.append(f"{name} {fmt_clock(i * bucket_ms, False):>8}| {row[i:i + per_line]}")
    return f"# OVERVIEW (1 char = {bucket_ms / 1000:g}s)\n" + "\n".join(rows) + "\n"


def top_peaks(values, step_ms, k, min_gap_ms, higher=True):
    v = np.nan_to_num(np.asarray(values, dtype=np.float64))
    if v.size < 3:
        return []
    cand = [i for i in range(1, len(v) - 1) if v[i] >= v[i - 1] and v[i] >= v[i + 1]]
    cand.sort(key=lambda i: -v[i])
    chosen = []
    for i in cand:
        if all(abs(i - j) * step_ms >= min_gap_ms for j in chosen):
            chosen.append(i)
            if len(chosen) >= k:
                break
    return sorted(i * step_ms for i in chosen)


def build_events(meta, arrs, A, speech, faces_kind, min_sil_ms, hit_k, level, ev_cap=600):
    L = []
    dur = meta["duration_ms"]
    if A is not None and A["dead"]:
        L.append("AUDIO: track is digital silence (no usable sound).")
    elif A is not None:
        L.append(f"AUDIO: median={A['median_db']:.0f}dB p90={A['p90_db']:.0f}dB silence_th={A['sil_th']:.0f}dB")
        tp = A.get("tempo")
        if tp:
            L.append(f"TEMPO: ~{tp['bpm']}bpm conf={tp['conf']} beat0={tp['beat0_ms']}ms (cut on beats = beat0 + n*{60000 / tp['bpm']:.0f}ms)")
        sil = silence_ranges(A, min_sil_ms)
        if sil:
            tot = len(sil)
            if tot > ev_cap:  # keep the longest silences (best cut points), still in time order
                sil = sorted(sorted(sil, key=lambda r: r[0] - r[1])[:ev_cap])
            L.append(f"SIL(>={min_sil_ms}ms, {tot}" + (f", longest {len(sil)} shown" if tot > len(sil) else "") + "): " + " ".join(f"{a}-{b}" for a, b in sil))
        if level <= 1:
            pk = top_peaks(A["db"], A["step_ms"], min(ev_cap, max(8, hit_k // 2)), 1500)
            if pk:
                L.append("PEAK: " + " ".join(str(t) for t in pk))
        if level <= 0 and A["on_t"]:
            idx = sorted(range(len(A["on_t"])), key=lambda i: -A["on_s"][i])[:min(hit_k, ev_cap)]
            L.append(f"HIT({len(idx)} strongest): " + " ".join(str(A["on_t"][i]) for i in sorted(idx)))
    if speech:
        gaps = []
        for a, b in zip(speech, speech[1:]):
            if b["s"] - a["e"] >= 450:
                gaps.append((b["s"] - a["e"], a["e"], f"{a['e']}-{b['s']}"))
        if gaps:
            tot = len(gaps)
            if tot > ev_cap:  # keep the longest pauses
                gaps = sorted(sorted(gaps, key=lambda g: -g[0])[:ev_cap], key=lambda g: g[1])
            L.append(f"PAUSE(>=450ms, {tot}" + (f", longest {len(gaps)} shown" if tot > len(gaps) else "") + "): " + " ".join(g[2] for g in gaps))
        first, last = speech[0], speech[-1]
        L.append(f"SPEECH: first word at {first['s']}ms, last ends {last['e']}ms, {len(speech)} segments")
    if level <= 1:
        t = arrs["t"]
        m = np.nan_to_num(arrs["mag"]) + np.nan_to_num(arrs["res"])
        if len(t) > 3:
            step = float(np.median(np.diff(t))) if len(t) > 1 else 250.0
            mp = top_peaks(m, step, 8, 3000)
            L.append("MOT: " + " ".join(str(int(t[min(len(t) - 1, int(p / step))])) for p in mp))
    if faces_kind != "off" and level <= 1:
        valid = ~np.isnan(arrs["fn"])
        fn = arrs["fn"][valid]
        t = arrs["t"][valid]
        rng, start = [], None
        for i in range(len(fn)):
            if fn[i] > 0 and start is None:
                start = int(t[i])
            if (fn[i] == 0 or i == len(fn) - 1) and start is not None:
                end = int(t[i])
                if end - start >= 1000:
                    rng.append(f"{start}-{end}")
                start = None
        if rng and level <= 1:
            L.append(f"FACE({faces_kind}, {len(rng)} ranges): " + " ".join(rng[:min(120, ev_cap)]))
        else:
            L.append(f"FACE({faces_kind}): none found")
    return "# EVENTS (ms of the original video)\n" + "\n".join(L) + "\n"


def shot_line(s, lab, level, wpm):
    a, kf = s["agg"], s["kf"]
    st = fmt_clock(s["start_ms"])
    en = fmt_clock(s["end_ms"])
    cut = "cont" if s["cont"] else ("start" if s["idx0"] else f"cut={s['cut']:.2f}")
    fl = f",F={','.join(lab['flags'])}" if lab["flags"] else ""
    if level >= 3:  # minimal line for very long videos: keeps every decision-relevant number, drops the fine look tags
        sx, sy, src = subject_xy(a, kf)
        parts = [f"{s['tag']}|{st}-{en}|{s['start_ms']}-{s['end_ms']}|{cut}{fl}", f"{a['cam']},act={a['act']}",
                 f"{lab['bright']}/l{int(round(a['luma']))} tx={kf['tex']}", f"SUBJ={sx:.2f},{sy:.2f},{src}"]
        if a["face_pct"] > 0 and not math.isnan(a["face_cx"]):
            parts.append(f"FC={a['face_n']}@{a['face_cx']:.2f},{a['face_cy']:.2f},h{int(round(a['face_h'] * 100))}%")
        au = s["audio"]
        parts.append("A=NONE" if au["type"] == "NONE" else f"A={au['type']},{au['mean_db']}dB")
        if wpm:
            parts.append(f"WPM={wpm}")
        return "|".join(parts)
    cam = f"{a['cam']},st={a['stab']:.2f},act={a['act']},mc={a['curve']}"
    if level == 0:
        cam += f",sp={a['cam_speed']:.1f},pk@{fmt_clock(a['peak_ms'])}"
    look = [f"{lab['bright']}/l{int(round(a['luma']))}"]
    if level == 0 or lab["cont"] != "M":
        look.append("c" + lab["cont"])
    if level == 0 or lab["sat"] != "M":
        look.append("s" + lab["sat"])
    if level == 0 or lab["tone"] != "N":
        look.append("t" + lab["tone"])
    look.append("sh" + lab["sharp"])
    look.append("tx=" + kf["tex"])
    if level == 0 or kf["vs"] != "EV":
        look.append("v=" + kf["vs"])
    if level == 0 or kf["ui"] != "L":
        look.append("ui=" + kf["ui"])
    if level == 0 or kf["skin"] >= 5:
        look.append(f"sk={kf['skin']}%")
    look.append(f"fc={kf['focus']}")
    if kf.get("scene") and level <= 1:
        look.append("sc=" + kf["scene"])
    if kf.get("txt"):
        look.append("txt=" + kf["txt"])
    parts = [f"{s['tag']}|{st}-{en}|{s['start_ms']}-{s['end_ms']}|{cut}{fl}", cam, "look=" + " ".join(look)]
    if level <= 1:
        g = [f"lp:{kf['lp']}"]
        if kf["hz"] is not None:
            g.append(f"hz={kf['hz']:.2f}")
        if kf["vp"] is not None:
            g.append(f"vp=({kf['vp'][0]:.2f},{kf['vp'][1]:.2f})")
        if abs(kf["tilt"]) >= 0.5:
            g.append(f"tilt={kf['tilt']:+.1f}")
        parts.append("G=" + ",".join(g))
        parts.append(f"D=p{a['par']:.2f},foe={a['foe']},b{a['blobs']}")
        parts.append("SIG=" + a["sig"] + (f"/{a['peak_hz']:.1f}Hz" if a["sig"] == "PERIODIC" else ""))
        parts.append("PAL=" + kf["pal"])
        if level == 0:
            parts.append("LAY=" + kf["layout"])
    sx, sy, src = subject_xy(a, kf)
    parts.append(f"SUBJ={sx:.2f},{sy:.2f},{src}")
    if a["face_pct"] > 0 and not math.isnan(a["face_cx"]):
        parts.append(f"FC={a['face_n']}@{a['face_cx']:.2f},{a['face_cy']:.2f},h{int(round(a['face_h'] * 100))}%({a['face_pct']}%t)")
    au = s["audio"]
    if au["type"] == "NONE":
        parts.append("A=NONE")
    else:
        ap = [au["type"], f"{au['mean_db']}dB"]
        if level == 0:
            ap.append(f"pk{au['peak_db']}")
        if au["silent_pct"] >= 10 or level == 0:
            ap.append(f"sil{au['silent_pct']}%")
        if au["hits"]:
            ap.append("h=" + ",".join(str(t) for t in au["hits"][: 4 if level == 0 else 2]))
        parts.append("A=" + ",".join(ap))
    if wpm:
        parts.append(f"WPM={wpm}")
    return "|".join(parts)


def header_text(video_path, meta, n_shots, n_base, faces_kind, tier, max_chars, has_tr, has_music=False, note=""):
    dur = fmt_clock(meta["duration_ms"], False)
    return (
        f"# VIDEO SIGNAL SHEET {VERSION} | cap={int(max_chars)}chars | detail-tier={tier} | shots={n_shots}/{n_base}\n"
        f"File: {Path(video_path).name} | duration={meta['duration_ms']}ms ({dur}) | {meta['width']}x{meta['height']} "
        f"({'portrait' if meta['height'] > meta['width'] else 'landscape' if meta['width'] > meta['height'] else 'square'}) "
        f"{meta['fps']:.2f}fps {meta['codec']} | audio={'yes' if meta['has_audio'] else 'NO'} | transcript={'yes' if has_tr else 'no'} | faces={faces_kind}\n"
        + (note + "\n" if note else "") + ("-" * 72) + "\n" + PLAN_SPEC_TEXT + ("-" * 72) + "\n" + LEGEND + ("-" * 72) + "\n"
    )


# ----------------------------------------------------------------------------------------------------------------
# shot merging (keeps the strongest cuts, merges the weakest neighbours first) and fitting into the size cap
# ----------------------------------------------------------------------------------------------------------------

def merge_down(base, target_n):
    """greedy: repeatedly join the neighbour pair with the weakest boundary (cut strength, favouring tiny shots)"""
    n = len(base)
    if target_n >= n or n <= 1:
        return [[i] for i in range(n)]
    groups = [[i] for i in range(n)]
    start = [base[i]["start_ms"] for i in range(n)]
    end = [base[i]["end_ms"] for i in range(n)]
    alive = [True] * n
    nxt = list(range(1, n)) + [-1]
    prv = [-1] + list(range(n - 1))

    def weight(i):  # cost of removing the boundary between i and nxt[i]
        j = nxt[i]
        dur = (end[j] - start[i]) / 1000.0
        return base[j]["cut"] + 0.02 * dur  # weak cut + short result = cheapest to merge

    heap = [(weight(i), i, j) for i in range(n - 1) for j in [i + 1]]
    heapq.heapify(heap)
    count = n
    ver = [0] * n
    while count > target_n and heap:
        w, i, j = heapq.heappop(heap)
        if not alive[i] or not alive[j] or nxt[i] != j:
            continue
        groups[i].extend(groups[j])
        end[i] = end[j]
        alive[j] = False
        nxt[i] = nxt[j]
        if nxt[j] != -1:
            prv[nxt[j]] = i
        count -= 1
        ver[i] += 1
        if nxt[i] != -1:
            heapq.heappush(heap, (weight(i), i, nxt[i]))
        if prv[i] != -1:
            heapq.heappush(heap, (weight(prv[i]), prv[i], i))
    return [groups[i] for i in range(n) if alive[i]]


def compose_shots(base, groups, arrs, A, sample_fps, face_ok):
    shots = []
    for gi, grp in enumerate(groups):
        first, last = base[grp[0]], base[grp[-1]]
        longest = max((base[i] for i in grp), key=lambda b: b["end_ms"] - b["start_ms"])
        i0, i1 = first["start_i"], last["end_i"]
        s = {
            "tag": f"S{gi + 1:03d}", "idx0": gi == 0, "start_ms": first["start_ms"], "end_ms": last["end_ms"],
            "cut": first["cut"], "cont": first["cont"] and len(grp) == 1, "kf": longest["kf"],
            "agg": aggregate(arrs, i0, i1, sample_fps, face_ok),
        }
        s["audio"] = seg_audio(A, s["start_ms"], s["end_ms"])
        shots.append(s)
    return shots


def speech_runs(sp, gap):
    """join sentences separated by <= gap ms into one run -> [[start_ms, end_ms, text], ...] (a run boundary is always a real pause)"""
    runs = []
    for it in sorted(sp, key=lambda x: x["s"]):
        t = " ".join(str(it["text"]).split())
        if not t:
            continue
        if runs and it["s"] - runs[-1][1] <= gap:
            runs[-1][1] = max(runs[-1][1], it["e"])
            runs[-1][2] += " " + t
        else:
            runs.append([it["s"], it["e"], t])
    return runs


def run_line(r, text=None):
    return f"  T{r[0]}-{r[1]} {r[2] if text is None else text}"


def _cut(t, n):
    return t if len(t) <= n else t[:n].rstrip() + "..."


def fit_runs(runs, budget):
    """-> list of lines for one shot that fits ~budget chars: shorten long runs first, then drop evenly spaced runs (time stays covered)"""
    full = [run_line(r) for r in runs]
    if budget is None or not runs or sum(len(x) + 1 for x in full) <= budget:
        return full
    for n in (220, 160, 120, 90, 64, 46, 34, 24):
        lines = [run_line(r, _cut(r[2], n)) for r in runs]
        if sum(len(x) + 1 for x in lines) <= budget:
            return lines
    lines = [run_line(r, _cut(r[2], 24)) for r in runs]
    avg = sum(len(x) + 1 for x in lines) / float(len(lines))
    k = int(max(1, min(len(lines), (budget - 28) // avg)))
    keep = sorted({int(j * len(lines) / k) for j in range(k)})
    out = [lines[j] for j in keep]
    if len(lines) > len(out):
        out.append(f"  ~{len(lines) - len(out)} more lines omitted")
    return out


def allot(raws, total, floor=70):
    """water-filling: small shots keep all their speech, big ones share what is left"""
    n = len(raws)
    if total is None or total >= sum(raws):
        return [None] * n
    out, rem, left = [0] * n, float(total), n
    for i in sorted(range(n), key=lambda q: raws[q]):
        b = max(floor, min(raws[i], rem / max(1, left)))
        out[i] = int(b)
        rem -= b
        left -= 1
    return out


def trim_music(txt, cap):
    if not txt or len(txt) <= cap:
        return txt
    lines = [l for l in txt.split("\n") if not l.startswith("  ")]  # drop the loudness PROFILE rows first
    t = "\n".join(lines)
    return t if len(t) <= cap else trim_chars(t, cap) + "\n"


def render_sheet(video_path, meta, base, arrs, A, speech, faces_kind, sample_fps, max_chars, min_sil_ms, music_txt="", visual=None):
    """
    Builds the sheet and GUARANTEES len(text) <= max_chars for any video length.
    1) try fixed detail tiers with every shot and the whole transcript;
    2) if none fits, bisect one 'fit scale' s in 0..1 that shrinks everything together: number of shots (weakest cuts merged first),
       share of speech text kept (spread over the whole video), event list sizes, music block. Largest s that fits wins.
    """
    cap = int(max_chars)
    face_ok = faces_kind != "off"
    has_tr = bool(speech)
    dur_s = max(1.0, meta["duration_ms"] / 1000.0)
    bucket_ms = 2000
    for b in (2000, 5000, 10000, 20000, 30000, 60000, 120000, 300000, 600000):
        bucket_ms = b
        if dur_s * 1000.0 / b <= 720:
            break
    overview = build_overview(meta, arrs, A, speech, bucket_ms)
    sp_sorted = sorted(speech, key=lambda x: (x["s"] + x["e"]) // 2)
    mids = [(x["s"] + x["e"]) // 2 for x in sp_sorted]
    n_base = len(base)
    shot_cache = {}
    ev_cache = {}

    def get_shots(n_groups):
        if n_groups not in shot_cache:
            groups = [[i] for i in range(n_base)] if n_groups >= n_base else merge_down(base, n_groups)
            shot_cache[n_groups] = compose_shots(base, groups, arrs, A, sample_fps, face_ok)
        return shot_cache[n_groups]

    def sp_slice(s):
        return sp_sorted[bisect.bisect_left(mids, s["start_ms"]):bisect.bisect_left(mids, s["end_ms"])]

    def build(n_groups, level, sp_mode, run_gap, ev_level, sp_scale, ev_cap, music_cap, fit_note=False):
        shots = get_shots(n_groups)
        sh = np.array([s["agg"]["sharp"] for s in shots])
        med, p25, p75 = float(np.median(sh)), float(np.percentile(sh, 25)), float(np.percentile(sh, 75))
        labs, wpms, runs_l = [], [], []
        for s in shots:
            labs.append(label_shot(s, med, p25, p75))
            sp = speech_for(s, sp_slice(s), sp_mode) if has_tr else []
            words = sum(count_words(x["text"]) for x in sp)
            span_min = max(1e-3, (s["end_ms"] - s["start_ms"]) / 60000.0)
            wpms.append(int(round(words / span_min)) if words >= 4 and (s["end_ms"] - s["start_ms"]) >= 3000 else 0)
            runs_l.append(speech_runs(sp, run_gap))
        raws = [sum(len(run_line(r)) + 1 for r in rr) for rr in runs_l]
        budgets = allot(raws, None if sp_scale >= 1.0 else int(sp_scale * sum(raws)))
        blocks = []
        for s, lab, wpm, rr, bud in zip(shots, labs, wpms, runs_l, budgets):
            ln = shot_line(s, lab, level, wpm)
            tl = fit_runs(rr, bud)
            blocks.append(ln + ("\n" + "\n".join(tl) if tl else ""))
        hit_k = max(10, min(300, int(dur_s / 4)))
        ek = (ev_level, ev_cap, hit_k)
        if ek not in ev_cache:
            ev_cache[ek] = build_events(meta, arrs, A, speech, faces_kind, min_sil_ms, hit_k, ev_level, ev_cap)
        mt = trim_music(music_txt, music_cap)
        note = ""
        if fit_note:
            note = (f"AUTO-FIT: this video is long, so the sheet was fitted into {cap} chars and still covers the WHOLE video: shots merged to {len(shots)} of {n_base} "
                    f"(weakest cuts merged first), speech kept at ~{int(min(1.0, sp_scale) * 100)}% (long speech shortened with '...', some lines marked '~N more lines omitted'), "
                    f"event lists keep their longest items. Plan across the full length; cut at PAUSE / SIL / T-line boundaries.")
        head = header_text(video_path, meta, len(shots), n_base, faces_kind, f"L{level}/{sp_mode}/g{run_gap}/E{ev_level}" + (f"/fit{sp_scale:.2f}" if fit_note else ""),
                           cap, has_tr, bool(music_txt), note)
        return head + overview + ev_cache[ek] + mt + "# SHOTS\n" + "\n".join(blocks) + "\n", len(shots)

    allowance=min(cap//3,max(0,cap-10000))
    motion=getattr(visual,"motion",None)
    extra=motion.section(allowance//4) if motion else ""
    sequence=""
    if motion:
        from events24 import episodes
        sequence=episodes(visual,base,allowance//6)
    full=getattr(visual,'full',None)
    mapper=getattr(visual,'actions',None)
    actions=mapper.section(allowance//4) if mapper else ''
    scan=actions+(full.section(allowance//5) if full else '')
    evidence = scan+sequence+extra+visual.section(allowance-len(extra)-len(sequence)-len(scan)) if visual else ""
    evidence+=getattr(visual,"recognition","")
    room=cap-len(evidence)
    def finish(txt):
        before,sep,after=txt.partition("# SHOTS\n")
        return before+evidence+sep+after
    # 1) fixed tiers: every shot, whole transcript
    for lvl, spm, gap, evl in [(0, "full", 400, 0), (1, "dedupe", 400, 0), (2, "clean", 400, 1), (2, "clean", 900, 2), (3, "clean", 900, 2)]:
        txt, ns = build(n_base, lvl, spm, gap, evl, 1.0, 600, 10240)
        if len(txt) <= room:
            return finish(txt), ns, f"L{lvl}"

    # 2) shrink everything together; bisect the largest scale that fits
    floor_n = min(n_base, 10)

    def attempt(sc):
        n_t = int(round(floor_n + (n_base - floor_n) * sc))
        return build(n_t, 2 if sc >= 0.6 else 3, "clean", 900 if sc >= 0.35 else 2000, 2, sc, int(8 + 592 * sc), int(1500 + 8740 * sc), True)

    best, ns = attempt(0.0)
    if len(best)>room:
        evidence=""
        room=cap
    if len(best) > cap:
        raise RuntimeError(f"Cannot fit signal sheet into --max-chars {cap} even at minimum detail "
                           f"(got {len(best)} chars). Increase --max-chars.")
    lo, hi = 0.0, 1.0
    for _ in range(11):
        mid = (lo + hi) / 2.0
        txt, n2 = attempt(mid)
        if len(txt) <= room:
            best, ns, lo = txt, n2, mid
        else:
            hi = mid
    return finish(best), ns, f"auto-fit s={lo:.2f}"


# ----------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------

def pick_files_gui():
    import tkinter as tk
    from tkinter import filedialog
    root = tk.Tk()
    root.withdraw()
    v = filedialog.askopenfilename(title="Select video", filetypes=[("Video", "*.mp4 *.mkv *.mov *.webm *.avi *.3gp *.m4v"), ("All", "*.*")])
    if not v:
        return None, None
    t = filedialog.askopenfilename(title="Select transcript (JSON / JSONL / SRT) - Cancel to skip",
                                   filetypes=[("Transcript", "*.json *.jsonl *.srt *.vtt"), ("All", "*.*")])
    return v, (t or None)


REQUIRED_FILES = ("pp-ocrv6_tiny_det.onnx", "mobilenetv3_small.onnx", "imagenet_classes.txt")


def check_requirements(script_dir):
    """No fallbacks: every model file and library must exist, otherwise stop here and list ALL of them."""
    import importlib
    import shutil
    d = Path(script_dir)
    problems = []
    for name in REQUIRED_FILES:
        if not (d / name).exists():
            problems.append(f"missing file: {d / name}")
    if not sorted(d.glob("face_detection_yunet*.onnx")):
        problems.append(f"missing file: {d / 'face_detection_yunet*.onnx'}  (e.g. face_detection_yunet_2023mar.onnx)")
    for mod, pip in (("cv2", "opencv-python"), ("numpy", "numpy"), ("onnxruntime", "onnxruntime")):
        try:
            importlib.import_module(mod)
        except Exception as ex:
            problems.append(f"missing python package '{mod}' ({str(ex)[:80]}): pip install {pip}")
    for exe in ("ffmpeg", "ffprobe"):
        if shutil.which(exe) is None:
            problems.append(f"'{exe}' not found on PATH: install FFmpeg and add its bin folder to PATH")
    if problems:
        sys.exit("CANNOT START - required files / dependencies are missing:\n  - " + "\n  - ".join(problems))


def main():
    check_requirements(Path(__file__).resolve().parent)
    ap = argparse.ArgumentParser(description=f"Video signal sheet {VERSION}")
    ap.add_argument("video", nargs="?")
    ap.add_argument("transcript", nargs="?")
    ap.add_argument("--sample-fps", type=float, default=0.0, help="0 = automatic")
    ap.add_argument("--threshold", type=float, default=0.36, help="scene-cut strength 0..1")
    ap.add_argument("--min-shot", type=float, default=1.0)
    ap.add_argument("--max-shot", type=float, default=20.0, help="split long shots every N seconds (0 = never)")
    ap.add_argument("--min-silence-ms", type=int, default=0, help="0 = automatic (350 ms, longer for very long videos)")
    ap.add_argument("--transcript-unit", choices=["auto", "ms", "s"], default="auto")
    ap.add_argument("--max-chars", type=int, default=200000, help="hard ceiling for the sheet size; any video length is auto-fitted under it")
    ap.add_argument("--out", default="", help="output .txt path (default: next to the video)")
    ap.add_argument("--save-json", action="store_true")
    ap.add_argument("--classic",action="store_true",help="Original scan without native layer")
    ap.add_argument("--event-fps",type=float,default=0.0,help="Secondary probe fps (all decoded frames still checked in normal mode)")
    ap.add_argument("--no-ocr",action="store_true",help="Do not read screen text")
    ap.add_argument("--no-objects",action="store_true",help="Disable object tracking")
    ap.add_argument("--time-factor",type=float,default=5.0,help="Total target seconds per input second, maximum 5")
    args = ap.parse_args()
    if os.environ.get("SHEETCUT_NO_OCR")=="1":
        args.no_ocr=True
    if os.environ.get("SHEETCUT_NO_OBJECTS")=="1":
        args.no_objects=True
    if not 0 < args.time_factor <= 5:
        ap.error("time factor must be in (0,5]")
    if not 0 <= args.event_fps <= 60 or not 0 <= args.sample_fps <= 240:
        ap.error("Expected event FPS in [0,60] and sample FPS in [0,240]")

    started = STARTED
    if args.video:
        vp, tp = Path(args.video), args.transcript
    else:
        v, t = pick_files_gui()
        if not v:
            print("No video selected.")
            return
        vp, tp = Path(v), t
        started=time.monotonic()
    if not vp.exists():
        sys.exit(f"Video not found: {vp}")

    meta = probe_video(vp)
    if meta["duration_ms"] <= 0:
        sys.exit("Could not determine the video duration.")
    # Keep a hard backstop even if a decoder or native operation stalls.
    # The optional worker has its own earlier timeout and the base sheet
    # remains usable when only recognition runs out of time.
    import threading
    def expired():
        os.write(2,b"SheetCut time limit reached. Scan stopped before completion.\n")
        os._exit(124)
    watchdog=threading.Timer(max(.001,started+meta["duration_s"]*args.time_factor-time.monotonic()),expired)
    watchdog.daemon=True
    watchdog.start()
    speech = []
    if tp:
        speech = load_transcript(tp, meta["duration_ms"], args.transcript_unit)
        from speech28 import prepare
        speech = prepare(speech,vp,meta['has_audio'])

    sfps = args.sample_fps if args.sample_fps > 0 else auto_sample_fps(meta["duration_s"])
    global _TAGGER
    script_dir = Path(__file__).resolve().parent
    faces = FaceFinder(script_dir)
    _TAGGER = KeyframeTagger(script_dir)
    visual=None
    if not args.classic:
        from temporal_scan import AdaptiveVisual, rate
        visual=AdaptiveVisual(rate(meta,sfps,args.event_fps))
        from events24 import MotionEvents
        visual.motion=MotionEvents()
    arrs, base, dt_ms = scan_video(vp, meta, sfps, args.threshold, args.min_shot, args.max_shot, faces,visual=visual)
    if visual:
        from context25 import flow_events
        flow_events(arrs,base,visual.motion.add)
        visual.motion.finish()
        print(f"Motion event candidates: {len(visual.motion.rows)}")
        print(f"\nProbes: {visual.probes}, detail frames: {visual.frame_count}, extra burst checks: {visual.bursts}, face calls: {visual.face_calls}, change candidates: {len(visual.events)}")
    print()
    A = scan_audio(vp, meta["has_audio"])
    if tp:
        print(f"[3/3] Transcript: {Path(tp).name}")
        print(f"      {len(speech)} segments")
    else:
        print("[3/3] No transcript (visual + audio signals only).")
    min_sil = args.min_silence_ms or (350 if meta["duration_s"] <= 3600 else 500)
    music_txt = ""
    if visual and not (args.no_ocr and args.no_objects):
        from recognition23 import recognize
        seconds=meta["duration_s"]*args.time_factor
        deadline=started+seconds-min(10.,max(.65,seconds*.05))
        visual.recognition=recognize(vp,meta,not args.no_ocr,not args.no_objects,deadline,
                                     min(args.max_chars//4,max(0,args.max_chars-14000)),
                                     cuts=[x["start_ms"] for x in base if not x["cont"]],speech=speech,targets=visual.full.targets())
    txt, kept, tier = render_sheet(vp, meta, base, arrs, A, speech, faces.kind, sfps, args.max_chars, min_sil, music_txt,visual=visual)
    out = Path(args.out) if args.out else vp.with_name(vp.stem + "_sheet.txt")
    if out.resolve()==vp.resolve():
        raise ValueError("Output cannot replace the video")
    # Only replace the destination with a fully written result.
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",newline="",delete=False,dir=out.parent) as dst:
        dst.write(txt)
    os.replace(dst.name,out)
    watchdog.cancel()
    elapsed=time.monotonic()-started
    print(f"Sheet time {elapsed:.2f}s / target {meta['duration_s']*args.time_factor:.2f}s")
    print(f"\nDone: {out}\n  {len(txt)} chars (cap {args.max_chars}) | shots {kept}/{len(base)} | {tier}")
    print("  Paste the whole file into your AI, then tell it how you want the video edited.")

    if args.save_json:
        jp = out.with_suffix(".json")
        jp.write_text(json.dumps({"meta": meta, "shots": [{k: v for k, v in b.items() if k != "kf"} for b in base]}, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()