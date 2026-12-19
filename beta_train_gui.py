"""Dark desktop front end for the cached still-image LoRA trainer.

Read TODO.md and dev_notes.md before changing this script.
The GUI launches scripts/train_image_dataset.py as a separate process; it does
not duplicate or modify the training algorithm.
"""
from __future__ import annotations

import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from inference.lite_video.management.settings import (
    CONNECTOR_PROJECTION, GEMMA_GGUF, GEMMA_N_GPU_LAYERS, LTX_GGUF, VIDEO_VAE,
)

ROOT = Path(__file__).resolve().parent
TRAINER = ROOT / "scripts" / "train_image_dataset.py"
PREPROCESSOR = ROOT / "scripts" / "preprocess_image_dataset.py"
CHECKPOINT_DIR = ROOT / "training_runs" / "checkpoints"
ADAPTER_DIR = ROOT / "training_runs" / "adapters"
LOSS_LOG = ROOT / "training_runs" / "loss_history.csv"

BG = "#111318"
PANEL = "#1A1E26"
PANEL_ALT = "#222833"
BORDER = "#303846"
TEXT = "#E8EAF0"
MUTED = "#9AA4B2"
ACCENT = "#8B7CFF"
GREEN = "#4CC38A"
RED = "#F07178"
FONT = ("Segoe UI", 10)
MONO = ("Cascadia Mono", 9)


def newest_checkpoint(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    candidates = list(folder.glob("training_state_*.pt"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: (p.stat().st_mtime_ns, p.name))


def human_bytes(value: int | float | None) -> str:
    if value is None:
        return "—"
    amount = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if amount < 1024 or unit == "GB":
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return f"{amount:.1f} GB"


def gui_settings_file() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "SulphurLoRATrainer" / "gui_settings.json"


class TrainerGUI:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Sulphur LoRA Trainer · Beta")
        self.root.geometry("1320x900")
        self.root.minsize(1080, 760)
        self.root.configure(bg=BG)
        self.proc: subprocess.Popen | None = None
        self.reader_thread: threading.Thread | None = None
        self.events: queue.Queue = queue.Queue()
        self.preprocess_proc: subprocess.Popen | None = None
        self.preprocess_events: queue.Queue = queue.Queue()
        self.preprocess_error_payload: dict | None = None
        self.preprocess_output_tail: list[str] = []
        self.preprocess_stop_requested = False
        self.started_at = 0.0
        self.last_loss: float | None = None
        self.loss_values: list[float] = []
        self.current_epoch = 0
        self.total_epochs = 5
        self.current_image = "Waiting for training"
        self.current_stage = "Idle"
        self.current_phase = ""
        self.current_block = 0
        self.total_blocks = 48
        self._last_loss_file_signature = None
        self.settings_path = gui_settings_file()
        self.gui_settings = self._load_gui_settings()
        self._build_style()
        self._build_ui()
        self.dataset_var.trace_add("write", self._save_gui_settings)
        self.preprocess_dataset_var.trace_add("write", self._save_gui_settings)
        self._poll_events()
        self._poll_preprocess_events()
        self._refresh_checkpoint_label()
        self._load_loss_history(force=True)
        self._poll_loss_file()

    def _load_gui_settings(self) -> dict:
        try:
            data = json.loads(self.settings_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_gui_settings(self, *_args):
        data = {
            "training_dataset_path": self.dataset_var.get().strip(),
            "preprocessing_dataset_path": self.preprocess_dataset_var.get().strip(),
        }
        try:
            self.settings_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.settings_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
            os.replace(temporary, self.settings_path)
        except OSError as exc:
            print(f"[GUI settings] Could not save {self.settings_path}: {exc}", file=sys.stderr)

    def _build_style(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=BG, foreground=TEXT, font=FONT)
        style.configure("TFrame", background=BG)
        style.configure("TNotebook", background=BG, borderwidth=0,
                        bordercolor=BG, lightcolor=BG, darkcolor=BG,
                        tabmargins=(0, 0, 0, 0), padding=0)
        style.configure("TNotebook.Tab", background="#252B36", foreground=TEXT,
                        borderwidth=0, padding=(18, 9),
                        font=("Segoe UI Semibold", 10))
        style.map("TNotebook.Tab",
                  background=[("selected", "#29243D"), ("active", "#30394A")],
                  foreground=[("selected", "#FFFFFF"), ("active", TEXT)],
                  bordercolor=[("selected", "#29243D"), ("active", "#30394A")],
                  lightcolor=[("selected", "#29243D"), ("active", "#30394A")],
                  darkcolor=[("selected", "#29243D"), ("active", "#30394A")])
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
        style.configure("Panel.TLabel", background=PANEL, foreground=TEXT)
        style.configure("Title.TLabel", background=BG, foreground=TEXT,
                        font=("Segoe UI Semibold", 19))
        style.configure("Section.TLabel", background=PANEL, foreground=TEXT,
                        font=("Segoe UI Semibold", 11))
        style.configure("TEntry", fieldbackground=PANEL_ALT, foreground=TEXT,
                        insertcolor=TEXT, bordercolor=BORDER, padding=7)
        style.configure("TSpinbox", fieldbackground=PANEL_ALT, foreground=TEXT,
                        arrowcolor=TEXT, bordercolor=BORDER, padding=5)
        style.configure("TCheckbutton", background=PANEL, foreground=TEXT)
        style.map("TCheckbutton", background=[("active", PANEL)])
        style.configure("TButton", background=PANEL_ALT, foreground=TEXT,
                        bordercolor=BORDER, padding=(10, 7))
        style.map("TButton", background=[("active", "#30394A")])
        style.configure("Accent.TButton", background=ACCENT, foreground="#FFFFFF",
                        bordercolor=ACCENT, padding=(14, 9),
                        font=("Segoe UI Semibold", 10))
        style.map("Accent.TButton", background=[("active", "#7667EA")])
        style.configure("Stop.TButton", background="#4A252C", foreground="#FFDDE0",
                        bordercolor="#6B343D", padding=(12, 8))
        style.configure("Horizontal.TProgressbar", troughcolor=PANEL_ALT,
                        background=ACCENT, bordercolor=PANEL_ALT, lightcolor=ACCENT,
                        darkcolor=ACCENT, thickness=9)

    def _panel(self, parent, title: str):
        frame = ttk.Frame(parent, style="Panel.TFrame", padding=14)
        ttk.Label(frame, text=title, style="Section.TLabel").pack(anchor="w", pady=(0, 11))
        return frame

    def _attach_edit_menu(self, widget, *, readonly=False):
        menu = tk.Menu(widget, tearoff=0)
        if not readonly:
            menu.add_command(label="Cut", command=lambda: widget.event_generate("<<Cut>>"))
        menu.add_command(label="Copy", command=lambda: widget.event_generate("<<Copy>>"))
        if not readonly:
            menu.add_command(label="Paste", command=lambda: widget.event_generate("<<Paste>>"))
        menu.add_separator()

        def select_all():
            if isinstance(widget, tk.Text):
                widget.tag_add("sel", "1.0", "end-1c")
            else:
                widget.selection_range(0, "end")
                widget.icursor("end")
            return "break"

        menu.add_command(label="Select all", command=select_all)

        def show_menu(event):
            widget.focus_set()
            try:
                menu.tk_popup(event.x_root, event.y_root)
            finally:
                menu.grab_release()

        widget.bind("<Button-3>", show_menu)
        widget.bind("<Control-a>", lambda _event: select_all())
        widget.bind("<Control-A>", lambda _event: select_all())

    def _entry_row(self, parent, label, variable, browse=None):
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=4)
        ttk.Label(row, text=label, style="Muted.TLabel", width=17).pack(side="left")
        entry = ttk.Entry(row, textvariable=variable)
        entry.pack(side="left", fill="x", expand=True)
        self._attach_edit_menu(entry)
        if browse:
            ttk.Button(row, text="Browse", command=browse).pack(side="left", padx=(7, 0))
        return entry

    def _build_ui(self):
        header = ttk.Frame(self.root, padding=(22, 17, 22, 12))
        header.pack(fill="x")
        title_row = ttk.Frame(header)
        title_row.pack(fill="x")
        ttk.Label(title_row, text="Sulphur LoRA Trainer", style="Title.TLabel").pack(side="left")
        self.status = tk.Label(title_row, text="●  IDLE", bg=BG, fg=MUTED,
                               font=("Segoe UI Semibold", 10))
        self.status.pack(side="right")
        tk.Label(header, text="BETA  /  CACHED STILL-IMAGE TRAINING",
                 bg=BG, fg=MUTED, font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(3, 0))

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=18, pady=(0, 18))
        training_tab = ttk.Frame(self.notebook)
        preprocess_tab = ttk.Frame(self.notebook)
        self.notebook.add(training_tab, text="Training")
        self.notebook.add(preprocess_tab, text="Preprocessing")

        body = ttk.Frame(training_tab, padding=(0, 0, 0, 0))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=4, minsize=440)
        body.columnconfigure(1, weight=6, minsize=540)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 9))
        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew", padx=(9, 0))
        right.rowconfigure(3, weight=1)

        paths = self._panel(left, "Training files")
        paths.pack(fill="x", pady=(0, 10))
        self.dataset_var = tk.StringVar(
            value=self.gui_settings.get("training_dataset_path", "")
        )
        self.checkpoint_var = tk.StringVar(value=str(newest_checkpoint(CHECKPOINT_DIR) or CHECKPOINT_DIR / "training_state_001.pt"))
        self.adapter_var = tk.StringVar(value=str(ADAPTER_DIR / "feet_lora.safetensors"))
        self.loss_var = tk.StringVar(value=str(LOSS_LOG))
        self._entry_row(paths, "Dataset folder", self.dataset_var,
                        lambda: self._choose_dir(self.dataset_var))
        self._entry_row(paths, "Checkpoint", self.checkpoint_var,
                        lambda: self._choose_file(self.checkpoint_var, [("Training checkpoint", "*.pt")]))
        self._entry_row(paths, "Adapter filename / prefix", self.adapter_var,
                        lambda: self._choose_save(self.adapter_var, [("Safetensors", "*.safetensors")]))
        self._entry_row(paths, "Loss CSV", self.loss_var,
                        lambda: self._choose_save(self.loss_var, [("CSV", "*.csv")]))

        settings = self._panel(left, "Training settings")
        settings.pack(fill="x", pady=(0, 10))
        self.epochs_var = tk.StringVar(value="5")
        self.accum_var = tk.StringVar(value="2")
        self.limit_var = tk.StringVar(value="20")
        self.width_var = tk.StringVar(value="768")
        self.height_var = tk.StringVar(value="768")
        self.rank_var = tk.StringVar(value="2")
        self.lr_var = tk.StringVar(value="0.0001")
        self.trim_var = tk.StringVar(value="7")
        self.seed_var = tk.StringVar(value="1234")
        self._number_grid(settings, [
            ("Total epochs (resume target)", self.epochs_var), ("Gradient accumulation", self.accum_var),
            ("Image limit", self.limit_var), ("LoRA rank", self.rank_var),
            ("Width", self.width_var), ("Height", self.height_var),
            ("Learning rate", self.lr_var), ("Trim interval", self.trim_var),
            ("Seed", self.seed_var),
        ])
        self.resume_var = tk.BooleanVar(value=False)
        resume_row = ttk.Frame(settings, style="Panel.TFrame")
        resume_row.pack(fill="x", pady=(10, 0))
        ttk.Checkbutton(resume_row, text="Resume from exact checkpoint path (off by default)",
                        variable=self.resume_var).pack(side="left")
        ttk.Button(resume_row, text="Find latest", command=self._use_latest).pack(side="right")

        actions = ttk.Frame(left)
        actions.pack(fill="x", pady=(0, 10))
        self.start_button = ttk.Button(actions, text="▶  Start training",
                                       style="Accent.TButton", command=self.start_training)
        self.start_button.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.stop_button = ttk.Button(actions, text="■  Stop process",
                                      style="Stop.TButton", command=self.stop_training,
                                      state="disabled")
        self.stop_button.pack(side="left", padx=(5, 0))

        note = tk.Label(left, text="Stopping during an update can lose work since the last saved checkpoint.",
                        bg=BG, fg=MUTED, justify="left", wraplength=420,
                        font=("Segoe UI", 8))
        note.pack(anchor="w", pady=(0, 8))

        # Right: detailed live progress, resource metrics, loss graph and event log.
        overview = self._panel(right, "Live training")
        overview.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.epoch_label = self._metric_line(overview, "Epoch", "—")
        self.step_label = self._metric_line(overview, "Optimizer / micro step", "—")
        self.image_label = self._metric_line(overview, "Current image", "Waiting for process")
        self.stage_label = self._metric_line(overview, "Current operation", "Idle")
        self.phase_label = self._metric_line(overview, "Pass", "—")
        self.block_label = self._metric_line(overview, "Block progress", "—")
        self.block_bar = ttk.Progressbar(overview, mode="determinate", maximum=48)
        self.block_bar.pack(fill="x", pady=(8, 3))
        self.block_percent = tk.Label(overview, text="Waiting for first block event",
                                      bg=PANEL, fg=MUTED, font=MONO)
        self.block_percent.pack(anchor="e")

        metrics = self._panel(right, "System memory")
        metrics.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        metric_row = ttk.Frame(metrics, style="Panel.TFrame")
        metric_row.pack(fill="x")
        self.ram_label = self._metric_card(metric_row, "TRAINER PROCESS RSS", "—")
        self.vram_label = self._metric_card(metric_row, "GPU VRAM ALLOCATED", "—")
        self.reserved_label = self._metric_card(metric_row, "GPU VRAM RESERVED", "—")

        loss = self._panel(right, "Loss trend")
        loss.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        self.loss_value_label = tk.Label(loss, text="Current loss: —     Rolling loss: —",
                                         bg=PANEL, fg=MUTED, font=MONO)
        self.loss_value_label.pack(anchor="w")
        self.loss_canvas = tk.Canvas(loss, height=105, bg=PANEL_ALT,
                                     highlightthickness=1, highlightbackground=BORDER)
        self.loss_canvas.pack(fill="x", pady=(8, 0))
        self.loss_canvas.bind("<Configure>", lambda _e: self._draw_loss())

        logs = self._panel(right, "Live event stream")        logs.grid(row=3, column=0, sticky="nsew")
        logs.rowconfigure(0, weight=1)
        logs.columnconfigure(0, weight=1)
        log_wrap = ttk.Frame(logs, style="Panel.TFrame")
        log_wrap.pack(fill="both", expand=True)
        self.log_text = tk.Text(log_wrap, bg="#0D1015", fg="#C6CEDA",
                                insertbackground=TEXT, relief="flat", wrap="none",
                                font=MONO, height=12, padx=9, pady=8)
        self._attach_edit_menu(self.log_text, readonly=True)
        ybar = ttk.Scrollbar(log_wrap, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=ybar.set, state="disabled")
        self.log_text.pack(side="left", fill="both", expand=True)
        ybar.pack(side="right", fill="y")

        self._build_preprocess_tab(preprocess_tab)

    def _build_preprocess_tab(self, parent):
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)
        wrap = ttk.Frame(parent, padding=18)
        wrap.grid(row=0, column=0, sticky="nsew")
        wrap.columnconfigure(0, weight=1)

        source = self._panel(wrap, "Source dataset")
        source.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        # This is the source folder used by the current local preprocessing workflow.
        default_dataset = Path(r"C:\Users\User\PycharmProjects\anotherVideo\captioned_feet")
        self.preprocess_dataset_var = tk.StringVar(
            value=self.gui_settings.get("preprocessing_dataset_path", str(default_dataset))
        )
        self.preprocess_latents_var = tk.StringVar(value=str(ROOT / "cached_latents"))
        self.preprocess_conditioning_var = tk.StringVar(value=str(ROOT / "cached_conditioning"))
        self._entry_row(source, "Dataset folder", self.preprocess_dataset_var,
                        lambda: self._choose_dir(self.preprocess_dataset_var))
        self._entry_row(source, "Latent cache", self.preprocess_latents_var,
                        lambda: self._choose_dir(self.preprocess_latents_var))
        self._entry_row(source, "Conditioning cache", self.preprocess_conditioning_var,
                        lambda: self._choose_dir(self.preprocess_conditioning_var))

        assets = self._panel(wrap, "Model assets")
        assets.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        self.preprocess_vae_var = tk.StringVar(value=str(VIDEO_VAE))
        self.preprocess_gemma_var = tk.StringVar(value=str(GEMMA_GGUF))
        self.preprocess_projection_var = tk.StringVar(value=str(CONNECTOR_PROJECTION))
        self.preprocess_gguf_var = tk.StringVar(value=str(LTX_GGUF))
        self._entry_row(assets, "Video VAE", self.preprocess_vae_var,
                        lambda: self._choose_file(self.preprocess_vae_var, [("Safetensors", "*.safetensors")]))
        self._entry_row(assets, "Gemma GGUF", self.preprocess_gemma_var,
                        lambda: self._choose_file(self.preprocess_gemma_var, [("GGUF", "*.gguf")]))
        self._entry_row(assets, "Projection", self.preprocess_projection_var,
                        lambda: self._choose_file(self.preprocess_projection_var, [("Safetensors", "*.safetensors")]))
        self._entry_row(assets, "Sulphur GGUF", self.preprocess_gguf_var,
                        lambda: self._choose_file(self.preprocess_gguf_var, [("GGUF", "*.gguf")]))

        settings = self._panel(wrap, "Preprocessing settings")
        settings.grid(row=2, column=0, sticky="ew", pady=(0, 10))
        self.preprocess_width_var = tk.StringVar(value="768")
        self.preprocess_height_var = tk.StringVar(value="768")
        self.preprocess_limit_var = tk.StringVar(value="0")
        self.preprocess_gpu_layers_var = tk.StringVar(value=str(GEMMA_N_GPU_LAYERS))
        self.preprocess_force_var = tk.BooleanVar(value=False)
        self._number_grid(settings, [
            ("Width", self.preprocess_width_var),
            ("Height", self.preprocess_height_var),
            ("Image limit (0 = all)", self.preprocess_limit_var),
            ("Gemma GPU layers", self.preprocess_gpu_layers_var),
        ])
        ttk.Checkbutton(
            settings, text="Force rebuild existing cache entries",
            variable=self.preprocess_force_var,
        ).pack(anchor="w", pady=(8, 0))

        controls = ttk.Frame(wrap)
        controls.grid(row=3, column=0, sticky="ew", pady=(0, 10))
        self.preprocess_start_button = ttk.Button(
            controls, text="▶  Run preprocessing", style="Accent.TButton",
            command=self.start_preprocessing,
        )
        self.preprocess_start_button.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.preprocess_stop_button = ttk.Button(
            controls, text="■  Stop preprocessing", style="Stop.TButton",
            command=self.stop_preprocessing, state="disabled",
        )
        self.preprocess_stop_button.pack(side="left", padx=(5, 0))
        self.preprocess_status = ttk.Label(wrap, text="Idle")
        self.preprocess_status.grid(row=4, column=0, sticky="w", pady=(0, 6))

        log_panel = self._panel(wrap, "Preprocessing output")
        log_panel.grid(row=5, column=0, sticky="nsew")
        wrap.rowconfigure(5, weight=1)
        log_panel.rowconfigure(0, weight=1)
        log_panel.columnconfigure(0, weight=1)
        log_frame = ttk.Frame(log_panel, style="Panel.TFrame")
        log_frame.pack(fill="both", expand=True)
        self.preprocess_log = tk.Text(
            log_frame, bg="#0D1015", fg="#C6CEDA", insertbackground=TEXT,
            relief="flat", wrap="word", font=MONO, height=12, padx=9, pady=8,
        )
        self._attach_edit_menu(self.preprocess_log, readonly=True)
        scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.preprocess_log.yview)
        self.preprocess_log.configure(yscrollcommand=scroll.set, state="disabled")
        self.preprocess_log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

    def _append_preprocess_log(self, message: str):
        self.preprocess_log.configure(state="normal")
        self.preprocess_log.insert("end", message.rstrip() + "\n")
        lines = int(self.preprocess_log.index("end-1c").split(".")[0])
        if lines > 500:
            self.preprocess_log.delete("1.0", f"{lines - 400}.0")
        self.preprocess_log.see("end")
        self.preprocess_log.configure(state="disabled")

    def _build_preprocess_command(self) -> list[str]:
        dataset = Path(self.preprocess_dataset_var.get().strip())
        if not dataset.is_dir():
            raise ValueError("Select an existing preprocessing dataset folder.")
        width = int(self.preprocess_width_var.get())
        height = int(self.preprocess_height_var.get())
        limit = int(self.preprocess_limit_var.get())
        gpu_layers = int(self.preprocess_gpu_layers_var.get())
        if width < 32 or height < 32 or width % 32 or height % 32:
            raise ValueError("Preprocessing width and height must be multiples of 32.")
        if limit < 0 or gpu_layers < 0:
            raise ValueError("Image limit and Gemma GPU layers cannot be negative.")

        paths = [
            Path(self.preprocess_vae_var.get().strip()),
            Path(self.preprocess_gemma_var.get().strip()),
            Path(self.preprocess_projection_var.get().strip()),
            Path(self.preprocess_gguf_var.get().strip()),
        ]
        labels = ["Video VAE", "Gemma GGUF", "Connector projection", "Sulphur GGUF"]
        for label, path in zip(labels, paths):
            if not path.is_file():
                raise ValueError(f"{label} file not found:\n{path}")

        command = [
            sys.executable, str(PREPROCESSOR),
            "--dataset-root", str(dataset),
            "--latents-dir", self.preprocess_latents_var.get().strip(),
            "--conditioning-dir", self.preprocess_conditioning_var.get().strip(),
            "--width", str(width), "--height", str(height),
            "--vae", str(paths[0]), "--gemma", str(paths[1]),
            "--projection", str(paths[2]), "--gguf", str(paths[3]),
            "--gpu-layers", str(gpu_layers), "--limit", str(limit),
        ]
        if self.preprocess_force_var.get():
            command.append("--force")
        return command

    def start_preprocessing(self):
        if self.preprocess_proc and self.preprocess_proc.poll() is None:
            return
        if self.proc and self.proc.poll() is None:
            messagebox.showwarning(
                "Training is running",
                "Stop training before preprocessing. Both operations use the GPU and model assets.",
            )
            return
        if not PREPROCESSOR.is_file():
            messagebox.showerror("Preprocessor not found", f"Could not find:\n{PREPROCESSOR}")
            return
        try:
            command = self._build_preprocess_command()
        except (ValueError, OSError) as exc:
            messagebox.showerror("Check preprocessing settings", str(exc))
            return

        self.preprocess_error_payload = None
        self.preprocess_output_tail = []
        self.preprocess_stop_requested = False
        self._append_preprocess_log("COMMAND: " + subprocess.list2cmdline(command))
        self._append_preprocess_log("Launching preprocessing…")
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            self.preprocess_proc = subprocess.Popen(
                command, cwd=str(ROOT), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", bufsize=1, creationflags=creationflags,
            )
        except OSError as exc:
            messagebox.showerror("Preprocessing launch failed", str(exc))
            return
        self.preprocess_status.configure(text="Running")
        self.preprocess_start_button.configure(state="disabled")
        self.preprocess_stop_button.configure(state="normal")
        threading.Thread(
            target=self._read_preprocess_output,
            args=(self.preprocess_proc,),
            daemon=True,
        ).start()

    def _read_preprocess_output(self, process: subprocess.Popen):
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            self.preprocess_events.put(("line", line.rstrip("\r\n")))
        self.preprocess_events.put(("exit", process.wait()))

    def _poll_preprocess_events(self):
        processed = 0
        try:
            while processed < 100:
                kind, value = self.preprocess_events.get_nowait()
                processed += 1
                if kind == "line":
                    self._append_preprocess_log(value)
                    self.preprocess_output_tail.append(value)
                    if len(self.preprocess_output_tail) > 20:
                        del self.preprocess_output_tail[:-20]
                    try:
                        payload = json.loads(value)
                    except (json.JSONDecodeError, TypeError):
                        continue
                    if isinstance(payload, dict) and payload.get("event") == "block_progress":
                        stage = payload.get("stage", "Preprocessing")
                        image = payload.get("image")
                        sample = payload.get("sample")
                        total = payload.get("total")
                        detail = f" · {image}" if image else ""
                        if sample is not None and total is not None:
                            detail += f" · sample {sample + 1}/{total}"
                        self.preprocess_status.configure(text=f"{stage}{detail}")
                    elif isinstance(payload, dict) and payload.get("status") == "ok":
                        self.preprocess_status.configure(text="Completed successfully")
                    elif isinstance(payload, dict) and payload.get("status") == "error":
                        self.preprocess_error_payload = payload
                        self.preprocess_status.configure(text="Failed — see error details")
                        error_text = self._format_preprocess_error(payload)
                        self._append_preprocess_log("PREPROCESSING ERROR: " + error_text)
                elif kind == "exit":
                    self.preprocess_start_button.configure(state="normal")
                    self.preprocess_stop_button.configure(state="disabled")
                    if self.preprocess_stop_requested:
                        self.preprocess_status.configure(text="Stopped")
                    elif value == 0:
                        self.preprocess_status.configure(text="Completed successfully")
                    else:
                        self.preprocess_status.configure(text="Failed — see error details")
                        details = self._format_preprocess_error(self.preprocess_error_payload)
                        if not details:
                            details = "\n".join(self.preprocess_output_tail[-12:]).strip()
                        if not details:
                            details = "The process exited without reporting an error message."
                        messagebox.showerror(
                            "Preprocessing failed",
                            f"Preprocessing exited with code {value}.\n\n{details}",
                            parent=self.root,
                        )
                    self.preprocess_proc = None
        except queue.Empty:
            pass
        self.root.after(100, self._poll_preprocess_events)

    @staticmethod
    def _format_preprocess_error(payload: dict | None) -> str:
        if not isinstance(payload, dict):
            return ""
        error = str(payload.get("error", "")).strip()
        error_type = str(payload.get("error_type", "PreprocessingError")).strip()
        if not error:
            return ""
        known_prefixes = {
            "matching_caption_file_not_found:": "Missing caption file:",
            "empty_caption_file:": "Caption file is empty:",
            "dataset_image_missing_or_unsupported:": "Dataset image is missing or unsupported:",
            "model_asset_not_found:": "Model asset not found:",
            "dataset_root_not_found:": "Dataset folder not found:",
        }
        for prefix, readable in known_prefixes.items():
            if error.startswith(prefix):
                return f"{readable}\n{error[len(prefix):]}"
        return f"{error_type}: {error}"

    def stop_preprocessing(self):
        if self.preprocess_proc and self.preprocess_proc.poll() is None:
            if messagebox.askyesno(
                "Stop preprocessing?",
                "This terminates the current preprocessing process. Completed cache files remain available.",
            ):
                self.preprocess_stop_requested = True
                self.preprocess_proc.terminate()
                self._append_preprocess_log("Stop requested. Completed cache files are preserved.")

    def _number_grid(self, parent, items):
        grid = ttk.Frame(parent, style="Panel.TFrame")
        grid.pack(fill="x")
        for index, (label, variable) in enumerate(items):
            r, c = divmod(index, 2)
            cell = ttk.Frame(grid, style="Panel.TFrame")
            cell.grid(row=r, column=c, sticky="ew", padx=(0 if c == 0 else 8, 0), pady=4)
            grid.columnconfigure(c, weight=1)
            ttk.Label(cell, text=label, style="Muted.TLabel").pack(anchor="w")
            entry = ttk.Entry(cell, textvariable=variable, width=16)
            entry.pack(fill="x", pady=(3, 0))
            self._attach_edit_menu(entry)

    def _metric_line(self, parent, label, value):
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=2)
        ttk.Label(row, text=label, style="Muted.TLabel", width=22).pack(side="left")
        value_label = ttk.Label(row, text=value, style="Panel.TLabel")
        value_label.pack(side="left", fill="x", expand=True)
        return value_label

    def _metric_card(self, parent, label, value):
        card = ttk.Frame(parent, style="Panel.TFrame", padding=(9, 7))
        card.pack(side="left", fill="x", expand=True, padx=(0, 7))
        tk.Label(card, text=label, bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 7, "bold")).pack(anchor="w")
        value_label = tk.Label(card, text=value, bg=PANEL, fg=TEXT,
                               font=("Segoe UI Semibold", 12))
        value_label.pack(anchor="w", pady=(3, 0))
        return value_label

    def _choose_dir(self, variable):
        value = filedialog.askdirectory()
        if value:
            variable.set(value)

    def _choose_file(self, variable, types):
        value = filedialog.askopenfilename(filetypes=types)
        if value:
            variable.set(value)
            if variable is self.checkpoint_var:
                self.resume_var.set(True)

    def _choose_save(self, variable, types):
        value = filedialog.asksaveasfilename(filetypes=types,
                                             defaultextension=types[0][1].replace("*", ""))
        if value:
            variable.set(value)

    def _use_latest(self):
        selected = newest_checkpoint(Path(self.checkpoint_var.get()).parent)
        if selected is None:
            selected = newest_checkpoint(CHECKPOINT_DIR)
        if selected:
            self.checkpoint_var.set(str(selected))
            self.resume_var.set(True)
            self._refresh_checkpoint_label()
        else:
            messagebox.showinfo("No checkpoint", "No training_state_*.pt file was found.")

    def _refresh_checkpoint_label(self):
        path = Path(self.checkpoint_var.get())
        if path.is_file():
            self.status.configure(text="●  CHECKPOINT FOUND", fg=GREEN)

    def _append_log(self, message: str):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message.rstrip() + "\n")
        lines = int(self.log_text.index("end-1c").split(".")[0])
        if lines > 500:
            self.log_text.delete("1.0", f"{lines - 400}.0")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _load_loss_history(self, *, force=False):
        """Load the selected CSV so the graph survives GUI restarts."""
        raw_path = self.loss_var.get().strip()
        path = Path(raw_path).expanduser() if raw_path else None
        signature = None
        rows = []
        if path is not None and path.is_file():
            try:
                stat = path.stat()
                signature = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
                with path.open("r", newline="", encoding="utf-8-sig") as handle:
                    for row in csv.DictReader(handle):
                        try:
                            loss = float(row.get("loss", ""))
                        except (TypeError, ValueError):
                            continue
                        if not (loss == loss and abs(loss) != float("inf")):
                            continue
                        rows.append((loss, row.get("rolling_loss_10", "")))
            except (OSError, csv.Error):
                return

        if not force and signature == self._last_loss_file_signature:
            return
        self._last_loss_file_signature = signature
        self.loss_values = [item[0] for item in rows]
        if rows:
            latest_loss = rows[-1][0]
            try:
                rolling = float(rows[-1][1])
            except (TypeError, ValueError):
                rolling = latest_loss
            self.last_loss = latest_loss
            self.loss_value_label.configure(
                text=f"Current loss: {latest_loss:.6f}     Rolling loss: {rolling:.6f}"
            )
        else:
            self.last_loss = None
            self.loss_value_label.configure(text="Current loss: —     Rolling loss: —")
        self._draw_loss()

    def _poll_loss_file(self):
        # Also notices a CSV path edited directly in the GUI.
        self._load_loss_history()
        self.root.after(1000, self._poll_loss_file)

    def _draw_loss(self):        canvas = self.loss_canvas
        canvas.delete("all")
        width = max(10, canvas.winfo_width())
        height = max(10, canvas.winfo_height())
        values = self.loss_values[-120:]
        if len(values) < 2:
            canvas.create_text(width // 2, height // 2, text="Loss curve appears as training progresses",
                               fill=MUTED, font=FONT)
            return
        low, high = min(values), max(values)
        spread = max(0.001, high - low)
        points = []
        for i, value in enumerate(values):
            x = 8 + i * (width - 16) / max(1, len(values) - 1)
            y = height - 8 - ((value - low) / spread) * (height - 20)
            points.extend((x, y))
        canvas.create_line(*points, fill=ACCENT, width=2, smooth=True)
        canvas.create_text(10, 8, anchor="nw", text=f"{high:.4f}", fill=MUTED, font=("Segoe UI", 7))
        canvas.create_text(10, height - 8, anchor="sw", text=f"{low:.4f}", fill=MUTED, font=("Segoe UI", 7))

    def _build_command(self) -> list[str]:
        dataset = Path(self.dataset_var.get().strip())
        if not dataset.is_dir():
            raise ValueError("Select an existing dataset folder.")
        values = {
            "epochs": int(self.epochs_var.get()),
            "gradient accumulation": int(self.accum_var.get()),
            "image limit": int(self.limit_var.get()),
            "width": int(self.width_var.get()),
            "height": int(self.height_var.get()),
            "rank": int(self.rank_var.get()),
            "trim interval": int(self.trim_var.get()),
            "seed": int(self.seed_var.get()),
            "learning rate": float(self.lr_var.get()),
        }
        if values["epochs"] < 1 or values["gradient accumulation"] < 1:
            raise ValueError("Epochs and gradient accumulation must be at least 1.")
        if values["image limit"] < 0 or values["trim interval"] < 1:
            raise ValueError("Image limit cannot be negative and trim interval must be positive.")
        if values["width"] < 32 or values["height"] < 32 or values["width"] % 32 or values["height"] % 32:
            raise ValueError("Width and height must be multiples of 32.")
        if values["rank"] < 1 or values["learning rate"] <= 0:
            raise ValueError("Rank and learning rate must be positive.")

        checkpoint = Path(self.checkpoint_var.get().strip())
        adapter = Path(self.adapter_var.get().strip())
        loss_log = Path(self.loss_var.get().strip())
        if not str(checkpoint) or not str(adapter) or not str(loss_log):
            raise ValueError("Checkpoint, adapter prefix and loss CSV paths are required.")
        command = [
            sys.executable, str(TRAINER), "--dataset-root", str(dataset),
            "--epochs", str(values["epochs"]),
            "--gradient-accumulation", str(values["gradient accumulation"]),
            "--limit", str(values["image limit"]),
            "--width", str(values["width"]), "--height", str(values["height"]),
            "--rank", str(values["rank"]), "--lr", str(values["learning rate"]),
            "--trim-interval", str(values["trim interval"]), "--seed", str(values["seed"]),
            "--checkpoint", str(checkpoint), "--adapter", str(adapter),
            "--loss-log", str(loss_log),
        ]
        if self.resume_var.get():
            if not checkpoint.is_file():
                raise ValueError("Resume is selected, but the checkpoint file does not exist.")
            command.append("--resume")
        return command

    def start_training(self):
        if self.preprocess_proc and self.preprocess_proc.poll() is None:
            messagebox.showwarning(
                "Preprocessing is running",
                "Stop preprocessing before training. Both operations use the GPU and model assets.",
            )
            return
        if self.proc and self.proc.poll() is None:
            return
        if not TRAINER.is_file():
            messagebox.showerror("Trainer not found", f"Could not find:\n{TRAINER}")
            return
        try:
            self.total_epochs = int(self.epochs_var.get())
            command = self._build_command()
        except (ValueError, OSError) as exc:
            messagebox.showerror("Check settings", str(exc))
            return
        self._append_log("COMMAND: " + subprocess.list2cmdline(command))
        self._append_log("Launching trainer…")
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            self.proc = subprocess.Popen(
                command, cwd=str(ROOT), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", bufsize=1, creationflags=creationflags,
            )
        except OSError as exc:
            messagebox.showerror("Launch failed", str(exc))
            return
        self.started_at = time.perf_counter()
        self._load_loss_history(force=True)
        self.status.configure(text="●  RUNNING", fg=GREEN)
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self._set_progress_idle()
        self.reader_thread = threading.Thread(target=self._read_output, daemon=True)
        self.reader_thread.start()

    def _read_output(self):
        process = self.proc
        if process is None or process.stdout is None:
            return
        for line in process.stdout:
            self.events.put(("line", line.rstrip("\r\n")))
        code = process.wait()
        self.events.put(("exit", code))

    def _set_progress_idle(self):
        self.current_stage = "Starting trainer"
        self.block_bar.configure(maximum=48, value=0)
        self.block_label.configure(text="Waiting for block events…")
        self.block_percent.configure(text="0%")
        self.stage_label.configure(text=self.current_stage)

    def _handle_event(self, payload):
        stage = payload.get("stage", "")
        if stage == "checkpoint_resumed":
            self.epoch_label.configure(text=f"Epoch {payload.get('epoch', '?')}")
            self.step_label.configure(text=f"{payload.get('optimizer_step', '?')} / {payload.get('micro_step', '?')}")
            self._append_log(f"Resumed checkpoint: {payload.get('checkpoint', '')}")
        elif stage == "bank_initialization_started":
            self.current_stage = "Preparing LoRA bank"
            self.current_block = int(payload.get("completed", 0))
            self.total_blocks = int(payload.get("total", 48))
            self.block_bar.configure(maximum=self.total_blocks, value=self.current_block)
            self.block_label.configure(text=f"LoRA bank · {self.current_block}/{self.total_blocks}")
            self.block_percent.configure(text=f"{100*self.current_block/max(1,self.total_blocks):.1f}%")
        elif stage == "bank_initialization_complete":
            self.current_block = int(payload.get("completed", 0))
            self.total_blocks = int(payload.get("total", 48))
            self.block_bar.configure(maximum=self.total_blocks, value=self.current_block)
            self.block_label.configure(text=f"LoRA bank · {self.current_block}/{self.total_blocks}")
            self.block_percent.configure(text=f"{100*self.current_block/max(1,self.total_blocks):.1f}%")
        elif stage in ("forward", "backward"):
            completed = int(payload.get("completed", 0))
            total = int(payload.get("total", 48))
            self.current_stage = "Forward pass" if stage == "forward" else "Backward recomputation"
            self.current_phase = stage
            self.current_block = completed
            self.total_blocks = total
            self.block_bar.configure(maximum=total, value=completed)
            block_id = int(payload.get("block_id", -1))
            self.block_label.configure(text=f"Block {block_id + 1 if block_id >= 0 else completed} / {total}")
            self.block_percent.configure(text=f"{payload.get('percent', 0):.1f}%  ·  {completed}/{total}")
            self.stage_label.configure(text=self.current_stage)
            self.phase_label.configure(text=stage.title())
        elif stage == "training_sample_started":
            self.current_image = payload.get("image", "—")
            self.epoch_label.configure(text=f"Epoch {payload.get('epoch', '?')} / {self.total_epochs}")
            self.step_label.configure(text=f"{payload.get('optimizer_step', '?')} / micro {payload.get('micro_step', '?')}")
            self.image_label.configure(text=self.current_image)
            self.stage_label.configure(text="Preparing image / timestep")
            self.block_bar.configure(maximum=48, value=0)
            self.block_label.configure(text="Waiting for forward pass")
            self.block_percent.configure(text="0%")
        elif stage == "training_progress":
            self.current_image = payload.get("image", self.current_image)
            self.last_loss = float(payload.get("loss", 0))
            rolling = float(payload.get("rolling_loss_10", self.last_loss))
            self.loss_values.append(self.last_loss)
            self.loss_value_label.configure(text=f"Current loss: {self.last_loss:.6f}     Rolling loss: {rolling:.6f}")
            self._draw_loss()
            self.epoch_label.configure(text=f"Epoch {payload.get('epoch', '?')} / {self.total_epochs}")
            self.step_label.configure(text=f"{payload.get('optimizer_step', '?')} / micro {payload.get('micro_step', '?')}")
            self.image_label.configure(text=self.current_image)
            self.stage_label.configure(text="Image microstep complete")
            self._memory(payload)
        elif stage == "optimizer_update_complete":
            self._append_log(f"Saved update {payload.get('optimizer_step')} · checkpoint {payload.get('checkpoint', '')}")
            self.stage_label.configure(text="Optimizer update + checkpoint saved")
        elif stage in ("working_set_trim", "bank_initialization_started",
                       "bank_initialization_complete", "adaln_complete",
                       "patchify_complete"):
            if stage == "working_set_trim":
                phase = payload.get("phase")
                location = " before backward" if phase == "forward_to_backward" else ""
                self._append_log(
                    f"Working-set trim{location} · released "
                    f"{human_bytes(payload.get('rss_released_bytes'))}"
                )
            elif stage == "adaln_complete":
                self.stage_label.configure(text=f"AdaLN ready · timestep {payload.get('timestep', '—')}")
            elif stage == "patchify_complete":
                self.stage_label.configure(text=f"Patchify complete · {payload.get('token_count', '—')} tokens")
        self._memory(payload)

    def _memory(self, payload):
        self.ram_label.configure(text=human_bytes(payload.get("ram_rss_bytes")))
        self.vram_label.configure(text=human_bytes(payload.get("vram_allocated_bytes")))
        self.reserved_label.configure(text=human_bytes(payload.get("vram_reserved_bytes")))

    def _poll_events(self):
        # Bound UI work per tick so bursts of block events cannot starve redraws or input.        processed = 0
        max_events_per_tick = 200
        try:
            while processed < max_events_per_tick:
                kind, value = self.events.get_nowait()
                processed += 1
                if kind == "line":
                    try:
                        payload = json.loads(value)
                    except (json.JSONDecodeError, TypeError):
                        self._append_log(value)
                        continue
                    if isinstance(payload, dict) and payload.get("event") == "block_progress":
                        self._handle_event(payload)
                    elif isinstance(payload, dict) and payload.get("status") == "error":
                        self._append_log("ERROR: " + str(payload.get("error", payload)))
                        self.status.configure(text="●  ERROR", fg=RED)
                    elif isinstance(payload, dict) and payload.get("status") == "ok":
                        self._append_log("Training completed successfully.")
                        self._append_log(json.dumps(payload, indent=2))
                    else:
                        self._append_log(value)
                elif kind == "exit":
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
                    if value == 0:
                        self.status.configure(text="●  COMPLETED", fg=GREEN)
                    else:
                        self.status.configure(text=f"●  EXIT {value}", fg=RED)
                    self.proc = None
        except queue.Empty:
            pass
        self.root.after(100, self._poll_events)

    def stop_training(self):
        if self.proc and self.proc.poll() is None:
            if messagebox.askyesno(
                "Stop training?",
                "This terminates the trainer immediately. Work after the last completed checkpoint may be lost. Continue?",
            ):
                self.proc.terminate()
                self._append_log("Stop requested. The last completed checkpoint remains available.")

def main():
    root = tk.Tk()
    TrainerGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()