#!/usr/bin/env python3
"""
SheetCut GUI Wizard (Tkinter, stdlib only)
Wraps: video_signal_sheet.py -> render_edit_plan.py -> add_images.py

Run:
    python sheetcut_gui.py
"""
import os
import re
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGES_DIR = BASE_DIR / "Supporting-images"


class SheetCutApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SheetCut Video Editor")
        self.geometry("920x680")
        self.minsize(780, 560)

        self.configure(bg="#1e1e1e")
        st=ttk.Style(self); st.theme_use("clam")
        st.configure("TButton", background="#333333", foreground="#e0e0e0", borderwidth=1, padding=6)
        st.map("TButton", background=[("active","#444444"),("disabled","#252526")], foreground=[("disabled","#666666")])
        st.configure("TCheckbutton", background="#1e1e1e", foreground="#e0e0e0", font=("Segoe UI",10))
        st.map("TCheckbutton", background=[("active","#1e1e1e")])
        st.configure("Horizontal.TProgressbar", troughcolor="#2d2d30", background="#2e7d32", thickness=14)
        st.configure("TEntry", fieldbackground="#252526", foreground="#e0e0e0", insertcolor="#ffffff")

        # User choices & state
        self.want_music = tk.BooleanVar(value=True)
        self.want_captions = tk.BooleanVar(value=True)
        self.video_path = tk.StringVar(value="")
        self.music_path = tk.StringVar(value="")
        self.images_dir = tk.StringVar(
            value=str(DEFAULT_IMAGES_DIR) if DEFAULT_IMAGES_DIR.exists() else ""
        )

        self.transcript_text = ""
        self.sheet_text = ""
        self.editplan_text = ""
        self.ass_text = ""

        self.rendered_video = None
        self.rendered_ass = None
        self.final_video = None
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="sheetcut_gui_"))

        self.steps = []
        self.step_idx = 0
        self.busy = False

        # Layout
        self.header = tk.Label(self, text="", font=("Segoe UI", 14, "bold"), anchor="w", padx=16, pady=10)
        self.header.pack(fill="x")

        self.body = tk.Frame(self, padx=16, pady=6)
        self.body.pack(fill="both", expand=True)

        prog_frame = tk.Frame(self, bg="#1e1e1e", padx=16, pady=2)
        prog_frame.pack(fill="x")
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(prog_frame, variable=self.progress_var, maximum=100, mode="determinate")
        self.progress_bar.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.progress_lbl = tk.Label(prog_frame, text="0%", width=5, anchor="e", bg="#1e1e1e", fg="#e0e0e0", font=("Segoe UI", 9, "bold"))
        self.progress_lbl.pack(side="right")
        self.log_box = tk.Text(prog_frame.master, height=4, bg="#121212", fg="#9cdcfe", font=("Consolas", 8), relief="flat", state="disabled")
        self.log_box.pack(fill="x", padx=12, pady=(0, 6))

        self.status = tk.Label(self, text="Ready", anchor="w", fg="#555", padx=16, pady=4)
        self.status.pack(fill="x")

        nav = tk.Frame(self, padx=16, pady=10)
        nav.pack(fill="x")
        self.btn_back = ttk.Button(nav, text="< Back", command=self.go_back)
        self.btn_back.pack(side="left")
        self.btn_next = ttk.Button(nav, text="Next >", command=self.go_next)
        self.btn_next.pack(side="right")

        for w in (self.header, self.body, self.status, nav):
            w.configure(bg="#1e1e1e")
        self.header.configure(fg="#ffffff"); self.status.configure(fg="#aaaaaa")
        def _dk(w):
            for ch in w.winfo_children():
                cls=ch.winfo_class()
                if cls in ("Frame","Label"): ch.configure(bg="#1e1e1e", fg="#e0e0e0") if cls=="Label" else ch.configure(bg="#1e1e1e")
                elif cls=="Text": ch.configure(bg="#252526", fg="#d4d4d4", insertbackground="#ffffff", selectbackground="#264f78")
                _dk(ch)
        self._dk=_dk
        self.rebuild_steps()
        if "--images" in sys.argv:
            if hasattr(self, "want_images"): self.want_images.set(True)
            self.show_step(len(self.steps)-2 if hasattr(self, "steps") else 5)
        else:
            self.show_step(0)

    def rebuild_steps(self):
        steps = ["options", "video", "sheet", "plan"]
        if self.want_music.get():
            steps.append("music")
        steps.append("render")
        if self.want_captions.get():
            steps.append("ass")
        steps.append("images")
        steps.append("done")
        self.steps = steps

    def clear_body(self):
        for w in self.body.winfo_children():
            w.destroy()

    def set_progress(self, pct, text=None, indeterminate=False):
        if indeterminate:
            self.progress_bar.config(mode="indeterminate")
            self.progress_bar.start(12)
            self.progress_lbl.config(text="...")
        else:
            self.progress_bar.stop()
            self.progress_bar.config(mode="determinate")
            pct = max(0.0, min(100.0, float(pct)))
            self.progress_var.set(pct)
            self.progress_lbl.config(text=f"{int(round(pct))}%")
        if text:
            self.status.config(text=text)

    def set_busy(self, flag, msg=""):
        self.busy = flag
        self.btn_back.config(state="disabled" if flag or self.step_idx == 0 else "normal")
        self.btn_next.config(state="disabled" if flag else "normal")
        if msg:
            self.status.config(text=msg)

    def show_step(self, idx):
        self.step_idx = idx
        name = self.steps[idx]
        self.clear_body()
        self.btn_back.config(state="normal" if idx > 0 and not self.busy else "disabled")
        self.btn_next.config(text="Next >", state="normal")

        builders = {
            "options": self.ui_options,
            "video": self.ui_video,
            "sheet": self.ui_sheet,
            "plan": self.ui_plan,
            "music": self.ui_music,
            "render": self.ui_render,
            "ass": self.ui_ass,
            "images": self.ui_images,
            "done": self.ui_done,
        }
        builders[name]()
        self._dk(self.body)

    # ------------------------------------------------------------------
    # Screens
    # ------------------------------------------------------------------
    def ui_options(self):
        self.header.config(text="Step 1 — Choose Options")
        f = tk.Frame(self.body, pady=24)
        f.pack(anchor="w")

        tk.Label(f, text="What do you want in the final video?", font=("Segoe UI", 16, "bold"), bg="#1e1e1e", fg="#ffffff").pack(anchor="w", pady=(0, 20))
        for var, txt in ((self.want_music, "Want Music in video  (picked at render stage, looped, 1/2 speaker volume)"), (self.want_captions, "Want Captions in video  (paste transcript JSON, review .ass before overlay)")):
            tk.Checkbutton(f, text=txt, variable=var, indicatoron=False, selectcolor="#2e7d32", bg="#2d2d30", fg="#e0e0e0", activebackground="#3e3e42", activeforeground="#ffffff", font=("Segoe UI", 13, "bold"), anchor="w", padx=16, pady=12, width=62, relief="flat", borderwidth=2).pack(anchor="w", pady=8)
        def _upd(*_):
            for w in f.winfo_children():
                if w.winfo_class()=="Checkbutton":
                    on=self.want_music.get() if "Music" in w.cget("text") else self.want_captions.get()
                    base=w.cget("text").lstrip("✓☐ ")
                    w.config(text=("✓  " if on else "☐  ")+base)
        self.want_music.trace_add("write", _upd); self.want_captions.trace_add("write", _upd); _upd()

    def ui_video(self):
        if not hasattr(self, "video_mode"): self.video_mode = tk.StringVar(value="transcript")
        self.header.config(text="Step 2 — Pick Video & Choose Mode")
        row = tk.Frame(self.body)
        row.pack(fill="x", pady=(6, 8))
        tk.Label(row, text="Pick the video you want to edit:", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        pick_row = tk.Frame(row)
        pick_row.pack(fill="x", pady=6)
        ttk.Entry(pick_row, textvariable=self.video_path).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ttk.Button(pick_row, text="Pick Video...", command=self.pick_video).pack(side="right")
        mode_box = tk.Frame(self.body)
        mode_box.pack(fill="x", pady=(4, 8))
        ttk.Radiobutton(mode_box, text="Pick video and paste transcript to generate sheet", variable=self.video_mode, value="transcript", command=lambda: self.show_step(self.step_idx)).pack(anchor="w", pady=2)
        ttk.Radiobutton(mode_box, text="Pick video and paste the already generated sheet", variable=self.video_mode, value="sheet", command=lambda: self.show_step(self.step_idx)).pack(anchor="w", pady=2)
        self.transcript_box = None
        self.existing_sheet_box = None
        if self.video_mode.get() == "sheet":
            tk.Label(self.body, text="Paste your already generated signal sheet below:", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 4))
            self.existing_sheet_box = scrolledtext.ScrolledText(self.body, wrap="word", font=("Consolas", 9))
            self.existing_sheet_box.pack(fill="both", expand=True)
            if getattr(self, "sheet_text", "") : self.existing_sheet_box.insert("1.0", self.sheet_text)
            self.btn_next.config(text="Use Sheet " + chr(62))
        else:
            if self.want_captions.get():
                tk.Label(self.body, text="Paste your transcript JSON (or SRT/VTT) below:", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(8, 4))
                self.transcript_box = scrolledtext.ScrolledText(self.body, wrap="word", font=("Consolas", 10))
                self.transcript_box.pack(fill="both", expand=True)
                if self.transcript_text: self.transcript_box.insert("1.0", self.transcript_text)
            self.btn_next.config(text="Generate Sheet " + chr(62))

    def ui_sheet(self):
        self.header.config(text="Step 3 — Signal Sheet (Copy to AI)")
        top = tk.Frame(self.body)
        top.pack(fill="x", pady=(0, 6))
        tk.Label(top, text="Copy this sheet and paste it into your AI to get editplan.json:").pack(side="left")
        ttk.Button(top, text="Copy Sheet", command=self.copy_sheet).pack(side="right")

        self.sheet_box = scrolledtext.ScrolledText(self.body, wrap="word", font=("Consolas", 9))
        self.sheet_box.pack(fill="both", expand=True)
        self.sheet_box.insert("1.0", self.sheet_text)

    def ui_plan(self):
        self.header.config(text="Step 4 — Paste AI Edit Plan (editplan.json)")
        tk.Label(self.body, text="Paste the JSON returned by your AI below:", font=("Segoe UI", 10, "bold")).pack(
            anchor="w", pady=(0, 6)
        )
        self.plan_box = scrolledtext.ScrolledText(self.body, wrap="word", font=("Consolas", 10))
        self.plan_box.pack(fill="both", expand=True)
        if self.editplan_text:
            self.plan_box.insert("1.0", self.editplan_text)

        if not self.want_music.get():
            self.btn_next.config(text="Render Video >")

    def ui_music(self):
        self.header.config(text="Step 5 — Pick Background Music")
        f = tk.Frame(self.body, pady=24)
        f.pack(fill="x")
        tk.Label(
            f,
            text="Select the background music file (will loop from 0:00 at 1/2 speaker volume):",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 10))

        row = tk.Frame(f)
        row.pack(fill="x")
        ttk.Entry(row, textvariable=self.music_path).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ttk.Button(row, text="Pick Music...", command=self.pick_music).pack(side="right")

        self.btn_next.config(text="Render Video >")

    def ui_render(self):
        if not hasattr(self,"render_mode"): self.render_mode=tk.StringVar(value="render")
        if not hasattr(self,"rv_var"): self.rv_var=tk.StringVar(value=self.rendered_video or "")
        self.header.config(text="Render Video - Choose Mode")
        mf=tk.Frame(self.body); mf.pack(fill="x",pady=(6,10))
        ttk.Radiobutton(mf,text="Render the video",variable=self.render_mode,value="render",command=lambda:self.show_step(self.step_idx)).pack(anchor="w",pady=2)
        ttk.Radiobutton(mf,text="Pick the already rendered video",variable=self.render_mode,value="existing",command=lambda:self.show_step(self.step_idx)).pack(anchor="w",pady=2)
        if self.render_mode.get()=="existing":
            tk.Label(self.body,text="Select already rendered video:",font=("Segoe UI",10,"bold")).pack(anchor="w",pady=(8,4))
            r=tk.Frame(self.body); r.pack(fill="x",pady=4)
            ttk.Entry(r,textvariable=self.rv_var).pack(side="left",fill="x",expand=True,padx=(0,8))
            ttk.Button(r,text="Pick Video...",command=lambda:self.rv_var.set(filedialog.askopenfilename(filetypes=[("Video","*.mp4 *.mkv *.mov *.avi"),("All","*.*")]) or self.rv_var.get())).pack(side="right")
            self.btn_next.config(text="Use Video "+chr(62))
        else:
            self.btn_next.config(text="Render Video "+chr(62))
            msg=("Already rendered: "+str(self.rendered_video)) if (self.rendered_video and Path(self.rendered_video).exists()) else "Click Render Video to run render_edit_plan.py."
            tk.Label(self.body,text=msg,wraplength=700,justify="left").pack(anchor="w",pady=(8,4))
    def ui_images(self):
        self.header.config(text="Supporting Images — Pick Folder")
        f = tk.Frame(self.body, pady=18)
        f.pack(fill="x")
        tk.Label(
            f,
            text="Select the folder containing your supporting images (and image_index_clean.json):",
            font=("Segoe UI", 10, "bold"),
        ).pack(anchor="w", pady=(0, 10))

        row = tk.Frame(f)
        row.pack(fill="x")
        ttk.Entry(row, textvariable=self.images_dir).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ttk.Button(row, text="Pick Folder...", command=self.pick_images_folder).pack(side="right")

        self.img_log = scrolledtext.ScrolledText(self.body, wrap="word", font=("Consolas", 9), state="disabled")
        self.img_log.pack(fill="both", expand=True, pady=(14, 0))

        self.btn_next.config(text="Process & Finish")

    def ui_done(self):
        self.header.config(text="Video Ready!")
        f = tk.Frame(self.body, pady=24)
        f.pack(fill="x")
        out = self.final_video or self.rendered_video
        tk.Label(f, text="Your finished video is saved at:", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(f, text=str(out), font=("Consolas", 10), fg="#0b5394", wraplength=840, justify="left").pack(
            anchor="w", pady=(8, 16)
        )
        btns = tk.Frame(f)
        btns.pack(anchor="w")
        ttk.Button(btns, text="Open Output Folder", command=lambda: self.open_folder(out)).pack(side="left", padx=(0, 8))
        ttk.Button(btns, text="Start Over", command=self.restart).pack(side="left")
        self.btn_next.config(text="Close", command=self.destroy)

    # ------------------------------------------------------------------
    # Actions & navigation
    # ------------------------------------------------------------------
    def pick_video(self):
        p = filedialog.askopenfilename(
            title="Select the video to edit",
            filetypes=[("Video", "*.mp4 *.mkv *.mov *.webm *.avi *.3gp *.m4v"), ("All", "*.*")],
        )
        if p:
            self.video_path.set(p)

    def pick_music(self):
        p = filedialog.askopenfilename(
            title="Select background music",
            filetypes=[("Audio", "*.mp3 *.wav *.m4a *.aac *.ogg *.flac"), ("All", "*.*")],
        )
        if p:
            self.music_path.set(p)

    def pick_images_folder(self):
        d = filedialog.askdirectory(
            title="Select supporting images folder",
            initialdir=self.images_dir.get() or str(BASE_DIR),
        )
        if d:
            self.images_dir.set(d)

    def copy_sheet(self):
        txt = self.sheet_box.get("1.0", "end-1c")
        self.clipboard_clear()
        self.clipboard_append(txt)
        self.status.config(text=f"Copied {len(txt)} chars to clipboard.")

    def append_log(self, text, widget=None):
        box = widget or getattr(self, "log_box", None)
        if not box or not box.winfo_exists():
            return
        box.config(state="normal")
        box.insert("end", text)
        box.see("end")
        box.config(state="disabled")

    def open_folder(self, path):
        if not path:
            return
        target = Path(path).parent
        if target.exists():
            os.startfile(str(target))

    def restart(self):
        self.video_path.set("")
        self.music_path.set("")
        self.transcript_text = ""
        self.sheet_text = ""
        self.editplan_text = ""
        self.ass_text = ""
        self.rendered_video = None
        self.rendered_ass = None
        self.final_video = None
        self.btn_next.config(command=self.go_next)
        self.rebuild_steps()
        self.show_step(0)

    def go_back(self):
        if self.busy or self.step_idx == 0:
            return
        self.show_step(self.step_idx - 1)

    def go_next(self):
        if self.busy:
            return
        name = self.steps[self.step_idx]

        if name == "options":
            self.rebuild_steps()
            self.show_step(self.step_idx + 1)

        elif name == "video":
            vp = self.video_path.get().strip()
            if not vp or not Path(vp).exists():
                messagebox.showwarning("Missing video", "Please pick a valid video file first.")
                return
            if hasattr(self, "video_mode") and self.video_mode.get() == "sheet":
                st = self.existing_sheet_box.get("1.0", "end-1c").strip() if getattr(self, "existing_sheet_box", None) else ""
                if not st:
                    messagebox.showwarning("Missing sheet", "Please paste your already generated signal sheet first.")
                    return
                self.sheet_text = st
                if "plan" in self.steps: self.show_step(self.steps.index("plan"))
                else: self.show_step(self.step_idx + 1)
                return
            if self.want_captions.get():
                self.transcript_text = self.transcript_box.get("1.0", "end-1c").strip()
                if not self.transcript_text:
                    messagebox.showwarning("Missing transcript", "Please paste your transcript JSON (or uncheck Captions).")
                    return
            self.set_busy(True, "Generating signal sheet (video_signal_sheet.py)...")
            self.set_progress(1, "Starting signal sheet...")
            threading.Thread(target=self._run_sheet_thread, daemon=True).start()

        elif name == "sheet":
            self.sheet_text = self.sheet_box.get("1.0", "end-1c")
            self.show_step(self.step_idx + 1)

        elif name == "plan":
            self.editplan_text = self.plan_box.get("1.0", "end-1c").strip()
            if not self.editplan_text:
                messagebox.showwarning("Missing edit plan", "Please paste editplan.json first.")
                return
            self.rendered_video = None  # force re-render if plan changed
            self.show_step(self.step_idx + 1)

        elif name == "music":
            mp = self.music_path.get().strip()
            if not mp or not Path(mp).exists():
                messagebox.showwarning("Missing music", "Please pick a valid music file (or go back and uncheck Music).")
                return
            self.rendered_video = None
            self.show_step(self.step_idx + 1)

        elif name == "render":
            if getattr(self,"render_mode",None) and self.render_mode.get()=="existing":
                rv=self.rv_var.get().strip()
                if not rv or not Path(rv).exists(): messagebox.showwarning("Missing video","Pick a valid rendered video file."); return
                self.rendered_video=rv
                ac=Path(rv).with_suffix(".ass")
                if ac.exists(): self.rendered_ass=str(ac); self.ass_text=ac.read_text(encoding="utf-8",errors="replace")
                self.show_step(self.step_idx+1); return
            if self.rendered_video and Path(self.rendered_video).exists(): self.show_step(self.step_idx+1); return
            self.set_busy(True,"Running render_edit_plan.py...")
            threading.Thread(target=self._run_render_thread,daemon=True).start()
        elif name == "ass":
            self.ass_text = self.ass_box.get("1.0", "end-1c")
            if self.rendered_ass:
                Path(self.rendered_ass).write_text(self.ass_text, encoding="utf-8")
            self.show_step(self.step_idx + 1)

        elif name == "images":
            folder = self.images_dir.get().strip()
            if not folder or not Path(folder).is_dir():
                messagebox.showwarning("Missing folder", "Please pick a valid supporting images folder.")
                return
            self.set_busy(True, "Running add_images.py...")
            threading.Thread(target=self._run_images_thread, daemon=True).start()

    # ------------------------------------------------------------------
    # Background workers
    # ------------------------------------------------------------------
    def _save_transcript_file(self):
        if not self.want_captions.get() or not self.transcript_text:
            return None
        t = self.transcript_text.lstrip()
        t_clean = t.lstrip(chr(0xfeff) + chr(32) + chr(9) + chr(13) + chr(10)); ext = '.json' if (t_clean.startswith((chr(123), chr(91))) or chr(34)+'start'+chr(34) in t_clean[:500]) else '.srt'
        out = self.tmp_dir / f"transcript{ext}"
        out.write_text(self.transcript_text, encoding="utf-8")
        return out

    def _run_sheet_thread(self):
        try:
            vp = Path(self.video_path.get().strip())
            tp = self._save_transcript_file()
            sheet_out = self.tmp_dir / f"{vp.stem}_sheet.txt"
            cmd = [sys.executable, str(BASE_DIR / "video_signal_sheet.py"), str(vp)]
            if tp:
                cmd.append(str(tp))
            cmd += ["--out", str(sheet_out)]

            proc = subprocess.Popen(cmd, cwd=str(BASE_DIR), env={**os.environ, 'PYTHONUTF8': '1', 'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1'}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
            out_lines, pct = [], 2.0
            for line in proc.stdout:
                out_lines.append(line)
                m = re.search(r'(\d+(?:\.\d+)?)\s*'+chr(37), line)
                m2 = re.search(r'\b(\d+)\s*/\s*(\d+)\b', line)
                if m: pct = max(pct, min(98.0, float(m.group(1))))
                elif m2 and int(m2.group(2)) != 0: pct = max(pct, min(98.0, 100.0 * int(m2.group(1)) / int(m2.group(2))))
                else: pct = min(97.0, pct + 0.5)
                msg = line.strip()[:60] or 'Generating signal sheet...'
                self.after(0, lambda v=pct, t=msg: self.set_progress(v, t))
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError((''.join(out_lines[-20:]) or 'Failed to generate sheet.').strip())

            self.sheet_text = sheet_out.read_text(encoding="utf-8")
            self.after(0, lambda: (self.set_progress(100, "Signal sheet ready."), self.set_busy(False), self.show_step(self.step_idx + 1)))
        except Exception as e:
            self.after(0, lambda err=str(e): (self.set_busy(False, "Error"), messagebox.showerror("Sheet Error", err)))

    def _run_render_thread(self):
        try:
            vp = Path(self.video_path.get().strip())
            plan_file = self.tmp_dir / "editplan.json"
            plan_file.write_text(self.editplan_text, encoding="utf-8")
            tp = self._save_transcript_file()

            cmd = [sys.executable, str(BASE_DIR / "render_edit_plan.py"), str(vp), str(plan_file)]
            if tp:
                cmd += ["--transcript", str(tp)]
            if self.want_music.get() and self.music_path.get().strip():
                cmd += ["--music", self.music_path.get().strip()]

            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR), env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            out_file = None
            self.after(0, lambda: self.set_progress(0, "Rendering clips..."))
            for line in proc.stdout:
                self.after(0, lambda ln=line: self.append_log(ln))
                m_pct = re.search(r"\((\d+)%,\s*ETA", line)
                if m_pct:
                    pv = int(m_pct.group(1))
                    self.after(0, lambda v=pv: self.set_progress(min(92, v)))
                elif line.startswith("[music]"):
                    self.after(0, lambda: self.set_progress(93, "Building music bed..."))
                elif line.startswith("[final]"):
                    self.after(0, lambda: self.set_progress(95, "Joining clips & normalizing audio..."))
                if line.startswith("Done: "):
                    out_file = line.split("Done: ", 1)[1].strip()
            proc.wait()

            if proc.returncode != 0 or not out_file or not Path(out_file).exists():
                raise RuntimeError("render_edit_plan.py failed. Check the log above.")

            self.rendered_video = out_file
            ass_cand = Path(out_file).with_suffix(".ass")
            if ass_cand.exists():
                self.rendered_ass = str(ass_cand)
                self.ass_text = ass_cand.read_text(encoding="utf-8")
            else:
                self.rendered_ass = None
                self.ass_text = ""

            def done_ui():
                self.set_progress(100, "Render complete!"); self.set_busy(False)
                self.show_step(self.step_idx + 1)

            self.after(0, done_ui)
        except Exception as e:
            self.after(0, lambda err=str(e): (self.set_busy(False, "Render failed"), messagebox.showerror("Render Error", err)))

    def _run_images_thread(self):
        try:
            rv = Path(self.rendered_video)
            folder = Path(self.images_dir.get().strip())
            cmd = [sys.executable, str(BASE_DIR / "add_images.py"), str(rv)]

            tr_cand = rv.with_suffix(".transcript.json")
            if tr_cand.exists():
                cmd.append(str(tr_cand))
            cmd += ["--folder", str(folder)]
            if self.want_captions.get() and self.rendered_ass and Path(self.rendered_ass).exists():
                cmd += ["--ass", str(self.rendered_ass)]

            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR), env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            out_file = None
            dur_s = 0.0
            try:
                from edit_common import probe_video
                dur_s = max(0.1, probe_video(rv)["duration_ms"] / 1000.0)
            except Exception:
                pass
            self.after(0, lambda: self.set_progress(0, "Adding supporting images..."))
            for line in proc.stdout:
                self.after(0, lambda ln=line: self.append_log(ln, widget=getattr(self, "img_log", None)))
                mt = re.search(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", line)
                if mt and dur_s > 0:
                    cur = int(mt.group(1)) * 3600 + int(mt.group(2)) * 60 + float(mt.group(3))
                    pv = min(99.0, (cur / dur_s) * 100.0)
                    self.after(0, lambda v=pv: self.set_progress(v))
                if line.startswith("Done: "):
                    out_file = line.split("Done: ", 1)[1].strip()
            proc.wait()

            if proc.returncode != 0:
                raise RuntimeError("add_images.py failed. Check the log above.")

            self.final_video = out_file or str(rv)
            self.after(0, lambda: (self.set_progress(100, "All done!"), self.set_busy(False), self.show_step(self.step_idx + 1)))
        except Exception as e:
            self.after(0, lambda err=str(e): (self.set_busy(False, "Error"), messagebox.showerror("Images Error", err)))


if __name__ == "__main__":
    app = SheetCutApp()
    app.mainloop()
