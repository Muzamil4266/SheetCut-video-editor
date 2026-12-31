#!/usr/bin/env python3
"""
SheetCut GUI Wizard (CustomTkinter)
Wraps: video_signal_sheet.py -> render_edit_plan.py -> add_images.py -> ffmpeg subtitles

Run:
    python sheetcut_gui.py
    python sheetcut_gui.py --images
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("green")

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGES_DIR = BASE_DIR / "Supporting-images"


class SheetCutApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("SheetCut Video Editor")
        self.geometry("940x700")
        self.minsize(780, 580)
        if sys.platform == "win32":
            self.after(200, lambda: self.state("zoomed"))

        # User choices & state
        self.want_music = tk.BooleanVar(value=True)
        self.want_captions = tk.BooleanVar(value=True)
        self.placement = tk.StringVar(value="Adaptive")
        self.want_images = tk.BooleanVar(value=True)

        self.video_path = tk.StringVar(value="")
        self.music_path = tk.StringVar(value="")
        self.images_dir = tk.StringVar(
            value=str(DEFAULT_IMAGES_DIR) if DEFAULT_IMAGES_DIR.exists() else ""
        )
        self.ass_path_var = tk.StringVar(value="")
        self.video_mode = tk.StringVar(value="transcript")
        self.render_mode = tk.StringVar(value="render")
        self.rv_var = tk.StringVar(value="")

        self.transcript_text = ""
        self.sheet_text = ""
        self.editplan_text = ""
        self.ass_text = ""

        self.rendered_video = None
        self.rendered_ass = None
        self.images_video = None
        self.final_video = None
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="sheetcut_gui_"))

        self.steps = []
        self.step_idx = 0
        self.busy = False

        # Layout
        self.header = ctk.CTkLabel(
            self,
            text="",
            font=ctk.CTkFont(family="Segoe UI", size=20, weight="bold"),
            anchor="w",
        )
        self.header.pack(fill="x", padx=20, pady=(16, 8))

        # Navigation bar
        nav = ctk.CTkFrame(self, fg_color="transparent")
        nav.pack(side="bottom", fill="x", padx=20, pady=(4, 10))

        self.btn_back = ctk.CTkButton(
            nav,
            text="< Back",
            width=110,
            fg_color="#333333",
            hover_color="#444444",
            command=self.go_back,
        )
        self.btn_back.pack(side="left")

        self.btn_next = ctk.CTkButton(
            nav, text="Next >", width=160, command=self.go_next
        )
        self.btn_next.pack(side="right")


        self.status = ctk.CTkLabel(
            self,
            text="Ready",
            anchor="w",
            text_color="#aaaaaa",
            font=ctk.CTkFont(family="Segoe UI", size=12),
        )
        self.status.pack(side="bottom", fill="x", padx=20, pady=(0, 4))

        # Live log ticker
        self.log_box = ctk.CTkTextbox(
            self,
            height=110,
            font=ctk.CTkFont(family="Consolas", size=11),
            fg_color="#121212",
            text_color="#9cdcfe",
            state="disabled",
        )
        self.log_box.pack(side="bottom", fill="x", padx=20, pady=(0, 4))

        # Progress bar + percentage
        prog_frame = ctk.CTkFrame(self, fg_color="transparent")
        prog_frame.pack(side="bottom", fill="x", padx=20, pady=(6, 4))

        self.progress_bar = ctk.CTkProgressBar(
            prog_frame, height=14, progress_color="#2e7d32"
        )
        self.progress_bar.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.progress_bar.set(0.0)

        self.progress_lbl = ctk.CTkLabel(
            prog_frame,
            text="0%",
            width=42,
            anchor="e",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        )
        self.progress_lbl.pack(side="right")

        self.body = ctk.CTkFrame(self, fg_color="transparent")
        self.body.pack(fill="both", expand=True, padx=20, pady=6)

        self.rebuild_steps()
        self.show_step(0)

    def captions_only(self):
        return self.want_captions.get() and not self.want_music.get() and not self.want_images.get()

    def rebuild_steps(self):
        if self.captions_only():
            self.steps = ["options", "video", "gen_ass", "ass", "done"]
            return
        steps = ["options", "video", "sheet", "plan"]
        if self.want_music.get():
            steps.append("music")
        steps.append("render")
        if self.want_images.get():
            steps.append("images")
        if self.want_captions.get():
            steps.append("ass")
        steps.append("done")
        self.steps = steps

    def clear_body(self):
        for w in self.body.winfo_children():
            w.destroy()

    def set_progress(self, pct, text=None, indeterminate=False):
        if indeterminate:
            self.progress_bar.configure(mode="indeterminate")
            self.progress_bar.start()
            self.progress_lbl.configure(text="...")
        else:
            self.progress_bar.stop()
            self.progress_bar.configure(mode="determinate")
            pct = max(0.0, min(100.0, float(pct)))
            self.progress_bar.set(pct / 100.0)
            self.progress_lbl.configure(text=f"{int(round(pct))}%")
        if text:
            self.status.configure(text=text)

    def set_busy(self, flag, msg=""):
        self.busy = flag
        self.btn_back.configure(
            state="disabled" if flag or self.step_idx == 0 else "normal"
        )
        self.btn_next.configure(state="disabled" if flag else "normal")
        if msg:
            self.status.configure(text=msg)

    def show_step(self, idx):
        self.step_idx = idx
        name = self.steps[idx]
        self.clear_body()
        self.btn_back.configure(
            state="normal" if idx > 0 and not self.busy else "disabled"
        )
        self.btn_next.configure(text="Next >", state="normal", command=self.go_next)

        builders = {
            "options": self.ui_options,
            "video": self.ui_video,
            "sheet": self.ui_sheet,
            "plan": self.ui_plan,
            "music": self.ui_music,
            "render": self.ui_render,
            "images": self.ui_images,
            "gen_ass": self.ui_gen_ass,
            "ass": self.ui_ass,
            "done": self.ui_done,
        }
        builders[name]()

    # ------------------------------------------------------------------
    # Screens
    # ------------------------------------------------------------------
    def ui_options(self):
        self.header.configure(text="Step 1 — Choose Options")
        card = ctk.CTkFrame(self.body)
        card.pack(fill="x", pady=16, padx=4)

        ctk.CTkLabel(
            card,
            text="What do you want in the final video?",
            font=ctk.CTkFont(family="Segoe UI", size=16, weight="bold"),
        ).pack(anchor="w", padx=20, pady=(20, 14))

        ctk.CTkSwitch(
            card,
            text="Want Music in video  (adaptive music level during speech)",
            variable=self.want_music,
            font=ctk.CTkFont(family="Segoe UI", size=13),
        ).pack(anchor="w", padx=20, pady=10)

        ctk.CTkSwitch(
            card,
            text="Want Captions in video  (pick .ass file to apply captions at the end)",
            variable=self.want_captions,
            font=ctk.CTkFont(family="Segoe UI", size=13),
        ).pack(anchor="w", padx=20, pady=10)

        ctk.CTkSwitch(
            card,
            text="Want Supporting Images in video  (overlay matched images from folder)",
            variable=self.want_images,
            font=ctk.CTkFont(family="Segoe UI", size=13),
        ).pack(anchor="w", padx=20, pady=(10, 22))

    def ui_video(self):
        self.header.configure(text="Step 2 — Pick Video & Choose Mode")

        top = ctk.CTkFrame(self.body, fg_color="transparent")
        top.pack(fill="x", pady=(4, 8))
        ctk.CTkLabel(
            top,
            text="Pick the video you want to edit:",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
        ).pack(anchor="w")

        pick_row = ctk.CTkFrame(top, fg_color="transparent")
        pick_row.pack(fill="x", pady=6)
        ctk.CTkEntry(pick_row, textvariable=self.video_path).pack(
            side="left", fill="x", expand=True, padx=(0, 8)
        )
        ctk.CTkButton(pick_row, text="Pick Video...", width=120, command=self.pick_video).pack(
            side="right"
        )

        self.transcript_box = None
        self.existing_sheet_box = None

        if self.captions_only():
            self.video_mode.set("transcript")
        else:
            mode_box = ctk.CTkFrame(self.body)
            mode_box.pack(fill="x", pady=(4, 10))
            ctk.CTkRadioButton(
                mode_box,
                text="Pick video and paste transcript to generate sheet" if self.want_captions.get() or self.want_images.get() else "Pick video to generate sheet",
                variable=self.video_mode,
                value="transcript",
                command=lambda: self.show_step(self.step_idx),
            ).pack(anchor="w", padx=14, pady=(10, 6))
            ctk.CTkRadioButton(
                mode_box,
                text="Pick video and paste the already generated sheet",
                variable=self.video_mode,
                value="sheet",
                command=lambda: self.show_step(self.step_idx),
            ).pack(anchor="w", padx=14, pady=(6, 10))

        if not self.captions_only() and self.video_mode.get() == "sheet":
            ctk.CTkLabel(
                self.body,
                text="Paste your already generated signal sheet below:",
                font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            ).pack(anchor="w", pady=(6, 4))
            self.existing_sheet_box = ctk.CTkTextbox(
                self.body, height=60, font=ctk.CTkFont(family="Consolas", size=12), border_width=4, border_color="#a855f7", state="normal"
            )
            self.existing_sheet_box.pack(fill="both", expand=True)
            if self.want_captions.get() or self.want_images.get():
                ctk.CTkLabel(self.body,text="Original timed transcript for captions or images (JSON, SRT or VTT)").pack(anchor="w")
                self.transcript_box=ctk.CTkTextbox(self.body,height=60)
                self.transcript_box.pack(fill="x")
                self.transcript_box.insert("1.0",self.transcript_text)
            self.existing_sheet_box._textbox.configure(insertbackground="#ffffff", insertwidth=3)
            self.after(80, lambda: self.existing_sheet_box.focus_set() if self.existing_sheet_box and self.existing_sheet_box.winfo_exists() else None)
            if self.sheet_text:
                self.existing_sheet_box.insert("1.0", self.sheet_text)
            self.btn_next.configure(text="Use Sheet >")
        else:
            if self.want_captions.get() or self.want_images.get():
                ctk.CTkLabel(
                    self.body,
                    text="Paste your transcript JSON (or SRT/VTT) below:",
                    font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
                ).pack(anchor="w", pady=(6, 4))
                self.transcript_box = ctk.CTkTextbox(
                    self.body, height=60, font=ctk.CTkFont(family="Consolas", size=12), border_width=4, border_color="#a855f7", state="normal"
                )
                self.transcript_box.pack(fill="both", expand=True)
                self.transcript_box._textbox.configure(insertbackground="#ffffff", insertwidth=3)
                self.after(80, lambda: self.transcript_box.focus_set() if self.transcript_box and self.transcript_box.winfo_exists() else None)
                if self.transcript_text:
                    self.transcript_box.insert("1.0", self.transcript_text)
            self.btn_next.configure(text="Generate .ass >" if self.captions_only() else "Generate Sheet >")

    def ui_sheet(self):
        self.header.configure(text="Step 3 — Signal Sheet (Copy to AI)")
        top = ctk.CTkFrame(self.body, fg_color="transparent")
        top.pack(fill="x", pady=(0, 6))
        ctk.CTkLabel(
            top, text="Copy this sheet and paste it into your AI to get editplan.json:"
        ).pack(side="left")
        ctk.CTkButton(top, text="Copy Sheet", width=110, command=self.copy_sheet).pack(
            side="right"
        )

        self.sheet_box = ctk.CTkTextbox(
            self.body, height=60, font=ctk.CTkFont(family="Consolas", size=11), border_width=4, border_color="#a855f7", state="normal"
        )
        self.sheet_box.pack(fill="both", expand=True)
        self.sheet_box.insert("1.0", self.sheet_text)

    def ui_plan(self):
        self.header.configure(text="Step 4 — Paste AI Edit Plan (editplan.json)")
        ctk.CTkLabel(
            self.body,
            text="Paste the JSON returned by your AI below:",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
        ).pack(anchor="w", pady=(0, 6))

        self.plan_box = ctk.CTkTextbox(
            self.body, height=60, font=ctk.CTkFont(family="Consolas", size=12), border_width=4, border_color="#a855f7", state="normal"
        )
        self.plan_box.pack(fill="both", expand=True)
        if self.editplan_text:
            self.plan_box.insert("1.0", self.editplan_text)

        if not self.want_music.get():
            self.btn_next.configure(text="Render Video >")

    def ui_music(self):
        self.header.configure(text="Step 5 — Pick Background Music")
        card = ctk.CTkFrame(self.body)
        card.pack(fill="x", pady=16)

        ctk.CTkLabel(
            card,
            text="Select the background music file (adaptive, targets half the voice RMS):",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
        ).pack(anchor="w", padx=16, pady=(16, 10))

        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 18))
        ctk.CTkEntry(row, textvariable=self.music_path).pack(
            side="left", fill="x", expand=True, padx=(0, 8)
        )
        ctk.CTkButton(row, text="Pick Music...", width=120, command=self.pick_music).pack(
            side="right"
        )

        self.btn_next.configure(text="Render Video >")

    def ui_render(self):
        self.header.configure(text="Render Video — Choose Mode")

        mode_box = ctk.CTkFrame(self.body)
        mode_box.pack(fill="x", pady=(6, 12))
        ctk.CTkRadioButton(
            mode_box,
            text="Render the video",
            variable=self.render_mode,
            value="render",
            command=lambda: self.show_step(self.step_idx),
        ).pack(anchor="w", padx=14, pady=(10, 6))
        ctk.CTkRadioButton(
            mode_box,
            text="Pick the already rendered video",
            variable=self.render_mode,
            value="existing",
            command=lambda: self.show_step(self.step_idx),
        ).pack(anchor="w", padx=14, pady=(6, 10))

        if self.render_mode.get() == "existing":
            ctk.CTkLabel(
                self.body,
                text="Select already rendered video:",
                font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            ).pack(anchor="w", pady=(8, 4))
            row = ctk.CTkFrame(self.body, fg_color="transparent")
            row.pack(fill="x", pady=4)
            ctk.CTkEntry(row, textvariable=self.rv_var).pack(
                side="left", fill="x", expand=True, padx=(0, 8)
            )
            ctk.CTkButton(
                row,
                text="Pick Video...",
                width=120,
                command=lambda: self.rv_var.set(
                    filedialog.askopenfilename(
                        filetypes=[("Video", "*.mp4 *.mkv *.mov *.avi"), ("All", "*.*")]
                    )
                    or self.rv_var.get()
                ),
            ).pack(side="right")
            self.btn_next.configure(text="Use Video >")
        else:
            self.btn_next.configure(text="Render Video >")
            msg = (
                f"Already rendered: {self.rendered_video}"
                if (self.rendered_video and Path(self.rendered_video).exists())
                else "Click Render Video to run render_edit_plan.py."
            )
            ctk.CTkLabel(
                self.body,
                text=msg,
                wraplength=760,
                justify="left",
                text_color="#81c784" if self.rendered_video else "#d4d4d4",
            ).pack(anchor="w", pady=(8, 4))

    def ui_images(self):
        self.header.configure(text="Supporting Images — Pick Folder")
        card = ctk.CTkFrame(self.body)
        card.pack(fill="x", pady=(6, 12))

        ctk.CTkLabel(
            card,
            text="Select the folder containing your supporting images (and image_index_clean.json):",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
        ).pack(anchor="w", padx=16, pady=(14, 8))

        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkEntry(row, textvariable=self.images_dir).pack(
            side="left", fill="x", expand=True, padx=(0, 8)
        )
        ctk.CTkButton(
            row, text="Pick Folder...", width=120, command=self.pick_images_folder
        ).pack(side="right")

        if self.rendered_video and not Path(self.rendered_video).with_suffix(".transcript.json").exists():
            def pick_timing():
                f=filedialog.askopenfilename(filetypes=[("Timed text","*.ass *.json *.jsonl *.vtt *.srt")])
                if f:
                    self.image_timing=f
                    if f.lower().endswith(".ass") and self.want_captions.get():self.ass_path_var.set(f)
                    self.append_log("Image timing file: "+f,widget=self.img_log)
            self.image_timing=""
            ctk.CTkButton(card,text="Pick timing for this video (ASS or transcript)",command=pick_timing).pack(anchor="w",padx=16,pady=6)
        style=ctk.CTkFrame(card,fg_color="transparent")
        style.pack(fill="x",padx=16,pady=(0,10))
        ctk.CTkLabel(style,text="Image placement").pack(side="left",padx=(0,12))
        ctk.CTkOptionMenu(style,variable=self.placement,width=215,
            values=["Adaptive","Upper background","Full background","Classic cards"]).pack(side="left")
        self.img_log = ctk.CTkTextbox(
            self.body,
            font=ctk.CTkFont(family="Consolas", size=11),
            fg_color="#121212",
            text_color="#d4d4d4",
            state="disabled",
        )
        self.img_log.pack(fill="both", expand=True)

        self.btn_next.configure(
            text="Next: Captions >" if self.want_captions.get() else "Process & Finish"
        )

    def ui_gen_ass(self):
        self.header.configure(text="Step 3 — .ass Captions File Generated")
        card = ctk.CTkFrame(self.body)
        card.pack(fill="x", pady=(6, 12))

        ass_out = getattr(self, "rendered_ass", "") or "(not generated)"
        ctk.CTkLabel(
            card,
            text="Saved .ass captions file:",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
        ).pack(anchor="w", padx=16, pady=(14, 4))
        ctk.CTkLabel(
            card,
            text=str(ass_out),
            font=ctk.CTkFont(family="Consolas", size=12),
            text_color="#81c784",
            wraplength=820,
            justify="left",
        ).pack(anchor="w", padx=16, pady=(0, 10))
        ctk.CTkButton(
            card,
            text="Open Folder",
            width=120,
            command=lambda: self.open_folder(ass_out),
        ).pack(anchor="w", padx=16, pady=(0, 14))

        preview = ctk.CTkTextbox(
            self.body,
            font=ctk.CTkFont(family="Consolas", size=11),
            fg_color="#121212",
            text_color="#d4d4d4",
            state="normal",
        )
        preview.pack(fill="both", expand=True)
        preview.insert("1.0", self.ass_text or "")
        preview.configure(state="disabled")
        self.btn_next.configure(text="Upload / Apply .ass >")

    def ui_ass(self):
        self.header.configure(text="Apply Captions — Pick .ass File")
        card = ctk.CTkFrame(self.body)
        card.pack(fill="x", pady=(6, 12))

        ctk.CTkLabel(
            card,
            text="Pick the .ass captions file to burn onto the video:",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
        ).pack(anchor="w", padx=16, pady=(14, 4))

        target_vid = self.images_video or self.rendered_video or "(none selected)"
        ctk.CTkLabel(
            card,
            text=f"Target video: {target_vid}",
            font=ctk.CTkFont(family="Consolas", size=11),
            text_color="#aaaaaa",
            wraplength=820,
            justify="left",
        ).pack(anchor="w", padx=16, pady=(0, 8))

        row = ctk.CTkFrame(card, fg_color="transparent")
        row.pack(fill="x", padx=16, pady=(0, 14))
        ctk.CTkEntry(
            row,
            textvariable=self.ass_path_var,
            placeholder_text="Leave empty to skip captions...",
        ).pack(side="left", fill="x", expand=True, padx=(0, 8))
        ctk.CTkButton(
            row, text="Pick .ass...", width=120, command=self.pick_ass_file
        ).pack(side="right")

        ctk.CTkLabel(
            self.body,
            text="Captions are ONLY applied if you pick an .ass file above.",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color="#81c784",
        ).pack(anchor="w", pady=(0, 6))

        self.ass_log = ctk.CTkTextbox(
            self.body,
            font=ctk.CTkFont(family="Consolas", size=11),
            fg_color="#121212",
            text_color="#d4d4d4",
            state="disabled",
        )
        self.ass_log.pack(fill="both", expand=True)

        self.btn_next.configure(text="Apply Captions & Finish")

    def ui_done(self):
        self.header.configure(text="Video Ready!")
        card = ctk.CTkFrame(self.body)
        card.pack(fill="x", pady=20)

        out = self.final_video or self.images_video or self.rendered_video
        ctk.CTkLabel(
            card,
            text="Your finished video is saved at:",
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
        ).pack(anchor="w", padx=20, pady=(20, 6))
        ctk.CTkLabel(
            card,
            text=str(out),
            font=ctk.CTkFont(family="Consolas", size=12),
            text_color="#81c784",
            wraplength=820,
            justify="left",
        ).pack(anchor="w", padx=20, pady=(0, 18))

        btns = ctk.CTkFrame(card, fg_color="transparent")
        btns.pack(anchor="w", padx=20, pady=(0, 20))
        ctk.CTkButton(
            btns, text="Open Output Folder", command=lambda: self.open_folder(out)
        ).pack(side="left", padx=(0, 10))
        ctk.CTkButton(
            btns,
            text="Start Over",
            fg_color="#333333",
            hover_color="#444444",
            command=self.restart,
        ).pack(side="left")

        self.btn_next.configure(text="Close", command=self.destroy)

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

    def pick_ass_file(self):
        ass_default = Path(r"C:\Shoby deathless laptop folder")
        init_dir = str(ass_default) if ass_default.exists() else (str(Path(self.rendered_video).parent) if self.rendered_video else str(BASE_DIR))
        p = filedialog.askopenfilename(
            title="Select .ass captions file",
            initialdir=init_dir,
            filetypes=[("ASS Subtitles", "*.ass"), ("All", "*.*")],
        )
        if p:
            self.ass_path_var.set(p)

    def copy_sheet(self):
        txt = self.sheet_box.get("1.0", "end-1c")
        self.clipboard_clear()
        self.clipboard_append(txt)
        self.status.configure(text=f"Copied {len(txt)} chars to clipboard.")

    def append_log(self, text, widget=None):
        box = widget or getattr(self, "log_box", None)
        if not box or not box.winfo_exists():
            return
        box.configure(state="normal")
        import time
        stamp = time.strftime("[%H:%M:%S] ")
        fresh = box.get("end-2c") in ("", "\n")
        for i, line in enumerate(text.splitlines(True)):
            if (i or fresh) and line.strip():
                line = stamp + line
            box.insert("end", line)
        box.see("end")
        box.configure(state="disabled")

    def open_folder(self, path):
        if not path:
            return
        target = Path(path).parent
        if target.exists():
            os.startfile(str(target))

    def restart(self):
        self.video_path.set("")
        self.music_path.set("")
        self.rv_var.set("")
        self.ass_path_var.set("")
        self.transcript_text = ""
        self.sheet_text = ""
        self.editplan_text = ""
        self.ass_text = ""
        self.rendered_video = None
        self.rendered_ass = None
        self.images_video = None
        self.final_video = None
        self.btn_next.configure(command=self.go_next)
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
            self.image_timing=""
            vp = self.video_path.get().strip()
            if not vp or not Path(vp).exists():
                messagebox.showwarning("Missing video", "Please pick a valid video file first.")
                return
            if self.captions_only():
                self.transcript_text = self.transcript_box.get("1.0", "end-1c").strip() if self.transcript_box else ""
                if not self.transcript_text:
                    messagebox.showwarning(
                        "Missing transcript",
                        "Please paste your transcript JSON (or SRT/VTT) first.",
                    )
                    return
                self.set_busy(True, "Generating .ass captions file...")
                self.set_progress(15, "Building .ass from transcript...")
                threading.Thread(target=self._run_gen_ass_thread, daemon=True).start()
                return
            if self.video_mode.get() == "sheet":
                st = (
                    self.existing_sheet_box.get("1.0", "end-1c").strip()
                    if self.existing_sheet_box
                    else ""
                )
                if not st:
                    messagebox.showwarning(
                        "Missing sheet", "Please paste your already generated signal sheet first."
                    )
                    return
                if self.transcript_box is not None:
                    self.transcript_text=self.transcript_box.get("1.0","end-1c").strip()
                if (self.want_images.get() or self.want_captions.get()) and not self.transcript_text:
                    messagebox.showwarning("Missing timing","Paste the original timed transcript with the sheet.")
                    return
                self.sheet_text = st
                self.show_step(self.steps.index("plan") if "plan" in self.steps else self.step_idx + 1)
                return
            if self.want_captions.get() or self.want_images.get():
                self.transcript_text = self.transcript_box.get("1.0", "end-1c").strip()
                if not self.transcript_text:
                    messagebox.showwarning(
                        "Missing transcript",
                        "Paste a timed transcript for captions or supporting images.",
                    )
                    return
            self.set_busy(True, "Generating signal sheet (video_signal_sheet.py)...")
            self.set_progress(1, "Starting signal sheet...")
            threading.Thread(target=self._run_sheet_thread, daemon=True).start()

        elif name == "gen_ass":
            self.show_step(self.steps.index("ass"))

        elif name == "sheet":
            self.sheet_text = self.sheet_box.get("1.0", "end-1c")
            self.show_step(self.step_idx + 1)

        elif name == "plan":
            self.editplan_text = self.plan_box.get("1.0", "end-1c").strip()
            if not self.editplan_text:
                messagebox.showwarning("Missing edit plan", "Please paste editplan.json first.")
                return
            self.rendered_video = None
            self.images_video = None
            self.show_step(self.step_idx + 1)

        elif name == "music":
            mp = self.music_path.get().strip()
            if not mp or not Path(mp).exists():
                messagebox.showwarning(
                    "Missing music",
                    "Please pick a valid music file (or go back and uncheck Music).",
                )
                return
            self.rendered_video = None
            self.images_video = None
            self.show_step(self.step_idx + 1)

        elif name == "render":
            if self.render_mode.get() == "existing":
                rv = self.rv_var.get().strip()
                if not rv or not Path(rv).exists():
                    messagebox.showwarning("Missing video", "Pick a valid rendered video file.")
                    return
                self.rendered_video = rv
                self.ass_path_var.set(str(Path(rv).with_suffix(".ass")) if Path(rv).with_suffix(".ass").is_file() else "")
                self.images_video = None
                self.show_step(self.step_idx + 1)
                return
            if self.rendered_video and Path(self.rendered_video).exists():
                self.show_step(self.step_idx + 1)
                return
            self.set_busy(True, "Running render_edit_plan.py...")
            threading.Thread(target=self._run_render_thread, daemon=True).start()

        elif name == "images":
            folder = self.images_dir.get().strip()
            if not folder or not Path(folder).is_dir():
                messagebox.showwarning(
                    "Missing folder", "Please pick a valid supporting images folder."
                )
                return
            if not self.rendered_video or not Path(self.rendered_video).exists():
                messagebox.showwarning(
                    "Missing video", "No rendered video selected. Go back to Render step first."
                )
                return
            if self.want_captions.get():
                self.images_video=None
                self.show_step(self.step_idx+1)
                return
            self.set_busy(True, "Running add_images.py...")
            threading.Thread(target=self._run_images_thread, daemon=True).start()

        elif name == "ass":
            ass_picked = self.ass_path_var.get().strip()
            if "images" in self.steps and (not ass_picked or Path(ass_picked).is_file()):
                self.img_log=self.ass_log
                self.set_busy(True,"Rendering images and captions...")
                threading.Thread(target=self._run_images_thread,daemon=True).start()
                return
            if not ass_picked:
                # User intentionally left .ass blank — do NOT apply captions
                self.final_video = self.images_video or self.rendered_video
                self.show_step(self.step_idx + 1)
                return
            if not Path(ass_picked).exists():
                messagebox.showwarning("Missing .ass file", "The selected .ass file does not exist.")
                return
            src_vid = self.images_video or self.rendered_video
            if not src_vid or not Path(src_vid).exists():
                messagebox.showwarning(
                    "Missing video", "No video available to apply captions to."
                )
                return
            self.set_busy(True, "Applying captions (.ass) with FFmpeg...")
            threading.Thread(target=self._run_ass_thread, daemon=True).start()

    # ------------------------------------------------------------------
    # Background workers
    # ------------------------------------------------------------------
    def _save_transcript_file(self):
        if not (self.want_captions.get() or self.want_images.get()) or not self.transcript_text:
            return None
        t_clean = self.transcript_text.lstrip("\ufeff \t\r\n")
        ext = (
            ".json"
            if (t_clean.startswith(("{", "[")) or '"start"' in t_clean[:500])
            else ".srt"
        )
        out = self.tmp_dir / f"transcript{ext}"
        out.write_text(self.transcript_text, encoding="utf-8")
        return out

    def _run_gen_ass_thread(self):
        try:
            from edit_common import load_transcript, probe_video
            from render_edit_plan import build_ass, caption_chunks

            vp = Path(self.video_path.get().strip())
            tp = self._save_transcript_file()
            if not tp:
                raise RuntimeError("No transcript provided.")

            meta = probe_video(vp)
            W, H, dur_ms = meta["width"], meta["height"], meta["duration_ms"]
            tr = load_transcript(tp, dur_ms)
            if any(r.get("estimated") for r in tr):
                self.after(0,lambda:messagebox.showwarning("Check caption timing",
                    "Some timestamps were incomplete. SheetCut estimated the affected times. Review those sections."))
            from speech28 import prepare
            notes=[]
            tr=prepare(tr,vp,meta["has_audio"],notes)
            cues = caption_chunks(tr, 0, dur_ms, 1.0, 4,meta["fps"])
            if not cues:
                raise RuntimeError("No caption cues could be generated from this transcript.")

            sample = " ".join(w for c in cues for w, _ in c["words"])
            cap_cfg = {"enabled": True, "style": "pop", "position": "bottom", "max_words": 4}
            ass_content = build_ass(W, H, cues, cap_cfg, [], sample)

            ass_dir = Path(r"C:\Shoby deathless laptop folder")
            ass_dir.mkdir(parents=True, exist_ok=True)
            ass_out = ass_dir / f"{vp.stem}.ass"
            ass_out.write_text(ass_content, encoding="utf-8")

            from timing30 import write_review
            write_review(ass_out,notes)
            if notes:
                msg="Review the .alignment.txt beside the ASS.\n"+"\n".join(notes[:4])
                self.after(0,lambda m=msg:messagebox.showinfo("Transcript timing",m))
            self.rendered_video = str(vp)
            self.images_video = None
            self.rendered_ass = str(ass_out)
            self.ass_text = ass_content
            self.ass_path_var.set(str(ass_out))

            self.after(
                0,
                lambda: (
                    self.set_progress(100, f".ass ready: {ass_out.name}"),
                    self.set_busy(False),
                    self.show_step(self.step_idx + 1),
                ),
            )
        except Exception as e:
            self.after(
                0,
                lambda err=str(e): (
                    self.set_busy(False, "Error"),
                    messagebox.showerror(".ass Error", err),
                ),
            )

    def _run_sheet_thread(self):
        try:
            vp = Path(self.video_path.get().strip())
            tp = self._save_transcript_file()
            sheet_out = self.tmp_dir / f"{vp.stem}_sheet.txt"
            cmd = [sys.executable, str(BASE_DIR / "video_signal_sheet.py"), str(vp)]
            if tp:
                cmd.append(str(tp))
            cmd += ["--out", str(sheet_out)]

            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                env={
                    **os.environ,
                    "PYTHONUTF8": "1",
                    "PYTHONIOENCODING": "utf-8",
                    "PYTHONUNBUFFERED": "1",
                    "SHEETCUT_GUI": "1",
                },
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            out_lines, pct = [], 2.0
            for line in proc.stdout:
                out_lines.append(line)
                self.after(0, lambda ln=line: self.append_log(ln))
                m = re.search(r"(\d+(?:\.\d+)?)\s*%", line)
                m2 = re.search(r"\b(\d+)\s*/\s*(\d+)\b", line)
                if m:
                    pct = max(pct, min(98.0, float(m.group(1))))
                elif m2 and int(m2.group(2)) != 0:
                    pct = max(pct, min(98.0, 100.0 * int(m2.group(1)) / int(m2.group(2))))
                else:
                    pct = min(97.0, pct + 0.5)
                msg = line.strip()[:60] or "Generating signal sheet..."
                self.after(0, lambda v=pct, t=msg: self.set_progress(v, t))
            proc.wait()
            if proc.returncode != 0:
                raise RuntimeError(("".join(out_lines[-20:]) or "Failed to generate sheet.").strip())

            self.sheet_text = sheet_out.read_text(encoding="utf-8")
            self.after(
                0,
                lambda: (
                    self.set_progress(100, "Signal sheet ready."),
                    self.set_busy(False),
                    self.show_step(self.step_idx + 1),
                ),
            )
        except Exception as e:
            self.after(
                0,
                lambda err=str(e): (
                    self.set_busy(False, "Error"),
                    messagebox.showerror("Sheet Error", err),
                ),
            )

    def _run_render_thread(self):
        try:
            vp = Path(self.video_path.get().strip())
            generated_ass = None
            timing_warning=False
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
                cwd=str(BASE_DIR),
                env={
                    **os.environ,
                    "PYTHONUTF8": "1",
                    "PYTHONIOENCODING": "utf-8",
                    "PYTHONUNBUFFERED": "1",
                    "SHEETCUT_GUI": "1",
                },
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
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
                if line.startswith("[alignment]") or "collapsed caption times" in line or "incomplete word timings" in line:
                    timing_warning=True
                if line.startswith("ASS ready: "):
                    generated_ass = line.split("ASS ready: ",1)[1].strip()
                if line.startswith("Done: "):
                    out_file = line.split("Done: ", 1)[1].strip()
            proc.wait()

            if proc.returncode != 0 or not out_file or not Path(out_file).exists():
                raise RuntimeError("render_edit_plan.py failed. Check the log above.")

            self.rendered_video = out_file
            if timing_warning:
                self.after(0,lambda:messagebox.showwarning("Check timing",
                    "Review the timing warnings in the log and the .alignment.txt beside the rendered video."))
            self.rendered_ass = generated_ass
            self.ass_path_var.set(generated_ass or "")
            if not self.want_images.get() and not self.want_captions.get():
                self.final_video = out_file

            self.after(
                0,
                lambda: (
                    self.set_progress(100, "Render complete!"),
                    self.set_busy(False),
                    self.show_step(self.step_idx + 1),
                ),
            )
        except Exception as e:
            self.after(
                0,
                lambda err=str(e): (
                    self.set_busy(False, "Render failed"),
                    messagebox.showerror("Render Error", err),
                ),
            )

    def _run_images_thread(self):
        try:
            rv = Path(self.rendered_video)
            folder = Path(self.images_dir.get().strip())
            cmd = [sys.executable, str(BASE_DIR / "add_images.py"), str(rv)]

            tr_cand = rv.with_suffix(".transcript.json")
            if tr_cand.exists():
                cmd.append(str(tr_cand))
            elif getattr(self,"image_timing",""):
                if self.image_timing.lower().endswith(".ass"):
                    cmd += ["--timing-ass",self.image_timing]
                else:cmd.append(self.image_timing)
            elif self.ass_path_var.get().strip():
                cmd += ["--timing-ass",self.ass_path_var.get().strip()]
            elif rv.resolve()==Path(self.video_path.get()).resolve() and self.transcript_text:
                cmd.append(str(self._save_transcript_file()))
            elif not rv.with_suffix(".ass").exists():
                raise RuntimeError("Choose a transcript or ASS timed to this rendered video in the images step.")
            cmd += ["--folder", str(folder),"--placement",self.placement.get().split()[0].lower()]
            if self.want_captions.get() and self.ass_path_var.get().strip():
                cmd+=["--ass",self.ass_path_var.get().strip()]

            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                env={
                    **os.environ,
                    "PYTHONUTF8": "1",
                    "PYTHONIOENCODING": "utf-8",
                    "PYTHONUNBUFFERED": "1",
                    "SHEETCUT_GUI": "1",
                },
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            placed=True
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
                self.after(0, lambda ln=line: self.append_log(ln))
                mt = re.search(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", line)
                if mt and dur_s > 0:
                    cur = int(mt.group(1)) * 3600 + int(mt.group(2)) * 60 + float(mt.group(3))
                    pv = min(99.0, (cur / dur_s) * 100.0)
                    self.after(0, lambda v=pv: self.set_progress(v))
                if line.startswith("Wanted ") and "placed 0." in line:placed=False
                if line.startswith("Done: "):
                    out_file = line.split("Done: ", 1)[1].strip()
            proc.wait()

            if proc.returncode != 0:
                raise RuntimeError("add_images.py failed. Check the log above.")

            if not placed:
                self.after(0,lambda: messagebox.showwarning("No images placed",
                    "No relevant, readable image fit safely. Check image metadata, timing and face coverage."))
            self.images_video = out_file or str(rv)
            self.final_video = self.images_video

            self.after(
                0,
                lambda: (
                    self.set_progress(100, "Overlay render complete." if out_file else "No suitable image placement found. Video unchanged."),
                    self.set_busy(False),
                    self.show_step(self.step_idx + 1),
                ),
            )
        except Exception as e:
            self.after(
                0,
                lambda err=str(e): (
                    self.set_busy(False, "Error"),
                    messagebox.showerror("Images Error", err),
                ),
            )

    def _run_ass_thread(self):
        try:
            src_vid = Path(self.images_video or self.rendered_video)
            ass_src = Path(self.ass_path_var.get().strip())

            out = src_vid.with_name(src_vid.stem + "_captions.mp4")
            n = 2
            while out.exists():
                out = src_vid.with_name(f"{src_vid.stem}_captions_{n}.mp4")
                n += 1

            work = Path(tempfile.mkdtemp(prefix="sheetcut_ass_"))
            try:
                (work / "captions.ass").write_bytes(ass_src.read_bytes())
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-stats",
                    "-i",
                    str(src_vid),
                    "-vf",
                    "subtitles=filename=captions.ass",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(out),
                ]
                dur_s = 0.0
                try:
                    from edit_common import probe_video
                    dur_s = max(0.1, probe_video(src_vid)["duration_ms"] / 1000.0)
                except Exception:
                    pass

                proc = subprocess.Popen(
                    cmd,
                    cwd=str(work),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                self.after(0, lambda: self.set_progress(0, "Burning captions into video..."))
                for line in proc.stdout:
                    self.after(0, lambda ln=line: self.append_log(ln, widget=getattr(self, "ass_log", None)))
                    self.after(0, lambda ln=line: self.append_log(ln))
                    mt = re.search(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)", line)
                    if mt and dur_s > 0:
                        cur = int(mt.group(1)) * 3600 + int(mt.group(2)) * 60 + float(mt.group(3))
                        pv = min(99.0, (cur / dur_s) * 100.0)
                        self.after(0, lambda v=pv: self.set_progress(v))
                proc.wait()
                if proc.returncode != 0 or not out.exists():
                    raise RuntimeError("FFmpeg failed while applying captions. Check the log above.")
            finally:
                shutil.rmtree(work, ignore_errors=True)

            self.final_video = str(out)
            self.after(
                0,
                lambda: (
                    self.set_progress(100, "Captions applied!"),
                    self.set_busy(False),
                    self.show_step(self.step_idx + 1),
                ),
            )
        except Exception as e:
            self.after(
                0,
                lambda err=str(e): (
                    self.set_busy(False, "Captions Error"),
                    messagebox.showerror("Captions Error", err),
                ),
            )


if __name__ == "__main__":
    app = SheetCutApp()
    app.mainloop()
