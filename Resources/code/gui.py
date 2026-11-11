"""
Графический интерфейс для оценки свежести овощей и фруктов.

Возможности:
    * анализ одного изображения;
    * пакетная обработка папки (включая вложенные папки);
    * выбор папок классов и копирование изображений в Resources/raw_img;
    * запуск prepare_data.py, train.py и inference.py из интерфейса;
    * просмотр готовых размеченных изображений из Resources/results/.

Запуск:
    python Resources/code/gui.py

Для работы нужны обученные веса в Resources/models/mobilenetv3_freshness.pth.
Интерфейс использует те же модель и трансформации, что и inference.py.
"""

import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

BASE_DIR = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = BASE_DIR / "Resources" / "models" / "mobilenetv3_freshness.pth"
RESULTS_DIR = BASE_DIR / "Resources" / "results"
RAW_DATA_DIR = BASE_DIR / "Resources" / "raw_img"
DATA_DIR = BASE_DIR / "Resources" / "img"

PREPARE_SCRIPT = BASE_DIR / "Resources" / "code" / "prepare_data.py"
TRAIN_SCRIPT = BASE_DIR / "Resources" / "code" / "train.py"
INFERENCE_SCRIPT = BASE_DIR / "Resources" / "code" / "inference.py"

CONFIDENCE_THRESHOLD = 0.65

# Порядок классов должен совпадать с CLASSES в dataset.py
CLASSES = ["FRESH", "MINOR_DEFECT", "SPOILED"]

CLASS_TITLES = {
    "FRESH": "Свежий",
    "MINOR_DEFECT": "Незначительные дефекты",
    "SPOILED": "Испорчен",
}

CLASS_COLORS = {
    "FRESH": "#2e9e44",
    "MINOR_DEFECT": "#d99a0b",
    "SPOILED": "#d64545",
}

CLASS_COLORS_BGR = {
    "FRESH": (0, 200, 0),
    "MINOR_DEFECT": (0, 200, 255),
    "SPOILED": (0, 0, 230),
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

BG = "#f4f5f7"
DARK = "#1f2430"
TEXT = "#1f2430"
MUTED = "#7a8291"
BORDER = "#e0e3e8"
ACCENT = "#2e9e44"
ACCENT_DARK = "#257f37"
PREVIEW_BG = "#151922"

GALLERY_COLUMNS = 3
GALLERY_THUMB_SIZE = (140, 105)
GALLERY_LIMIT = 200


def _enable_high_dpi():
    """Включает четкий рендеринг на экранах с высоким DPI (Windows)."""
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass


def _default_batch_dir():
    """Папка, предлагаемая для пакетной обработки по умолчанию."""
    return BASE_DIR / "Resources" / "img" / "test"


class FreshnessApp:
    def __init__(self, root):
        self.root = root
        self._model = None
        self._device = None
        self._model_lock = threading.Lock()
        self._ui_queue = queue.Queue()

        # Одиночный анализ
        self._image = None
        self._image_path = None
        self._photo = None
        self._result = None
        self._request_id = 0
        self._busy = False
        self._preview_size = (0, 0)

        # Пакетная обработка
        self._batch_running = False
        self._batch_cancel = None
        self._batch_records = []
        self._batch_by_iid = {}
        self._batch_selected_record = None
        self._batch_preview_image = None
        self._batch_preview_photo = None

        # Запуск скриптов подготовки/обучения/инференса
        self._script_running = False
        self._script_process = None
        self._script_stop_requested = False

        # Копирование выбранных папок классов в Resources/raw_img
        self._dataset_running = False
        self._dataset_cancel = None
        self.class_folder_vars = {
            class_name: tk.StringVar() for class_name in CLASSES
        }

        # Галерея результатов
        self._gallery_items = []
        self._gallery_photos = []
        self._gallery_queue = []
        self._gallery_total = 0
        self._gallery_shown = 0
        self._gallery_truncated = 0
        self._gallery_generation = 0
        self._gallery_dirty = True
        self._gallery_selected_card = None
        self._gallery_selected_path = None
        self._gallery_preview_image = None
        self._gallery_preview_photo = None
        self._gallery_metadata = {}

        self._setup_window()
        self._setup_styles()
        self._build_header()
        self._build_statusbar()
        self._build_notebook()
        self._bind_shortcuts()
        self._update_action_states()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Обновления из фоновых потоков передаются через очередь.
        self.root.after(30, self._process_ui_queue)
        # Загружаем модель в фоне, чтобы окно открывалось мгновенно.
        self.root.after(150, self._start_model_loading)

    # ------------------------------------------------------------------ UI --
    def _setup_window(self):
        self.root.title("Контроль свежести овощей и фруктов")

        # Высота подобрана так, чтобы правая панель с результатами
        # инференса отображалась целиком (класс, вероятности, порог,
        # устройство) без обрезания нижних строк.
        width, height = 1160, 880
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        width = min(width, max(960, screen_width - 80))
        height = min(height, max(720, screen_height - 100))
        self.root.geometry(f"{width}x{height}")
        self.root.minsize(960, 720)
        self.root.configure(bg=BG)

    def _setup_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", font=("Segoe UI", 10))
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("TButton", padding=(12, 7), font=("Segoe UI", 10), borderwidth=0)
        style.configure("Accent.TButton", background=ACCENT, foreground="white")
        style.map(
            "Accent.TButton",
            background=[("active", ACCENT_DARK), ("disabled", "#c9cdd4")],
            foreground=[("disabled", "#8b919c")],
        )
        style.configure("TSeparator", background=BORDER)
        style.configure("TCheckbutton", background=BG, foreground=TEXT)
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", padding=(16, 8), font=("Segoe UI", 10))
        style.map(
            "TNotebook.Tab",
            background=[("selected", "#ffffff")],
            foreground=[("selected", TEXT)],
        )
        style.configure("Treeview", rowheight=26, font=("Segoe UI", 9), background="#ffffff")
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

        style.configure(
            "Confidence.Horizontal.TProgressbar",
            troughcolor="#eceef2",
            background="#4a7dd6",
            bordercolor="#eceef2",
            lightcolor="#4a7dd6",
            darkcolor="#4a7dd6",
            thickness=8,
        )
        style.configure(
            "Batch.Horizontal.TProgressbar",
            troughcolor="#eceef2",
            background=ACCENT,
            bordercolor="#eceef2",
            lightcolor=ACCENT,
            darkcolor=ACCENT,
            thickness=8,
        )
        style.configure(
            "Status.Horizontal.TProgressbar",
            troughcolor="#d7dbe2",
            background=ACCENT,
            bordercolor="#d7dbe2",
            lightcolor=ACCENT,
            darkcolor=ACCENT,
            thickness=6,
        )
        for name, color in (
            ("Fresh", CLASS_COLORS["FRESH"]),
            ("Minor", CLASS_COLORS["MINOR_DEFECT"]),
            ("Spoiled", CLASS_COLORS["SPOILED"]),
        ):
            style.configure(
                f"{name}.Horizontal.TProgressbar",
                troughcolor="#eceef2",
                background=color,
                bordercolor="#eceef2",
                lightcolor=color,
                darkcolor=color,
                thickness=7,
            )

    def _build_header(self):
        header = tk.Frame(self.root, bg=DARK, padx=20, pady=14)
        header.pack(fill="x")

        left = tk.Frame(header, bg=DARK)
        left.pack(side="left")
        tk.Label(
            left,
            text="Контроль свежести",
            font=("Segoe UI", 17, "bold"),
            fg="white",
            bg=DARK,
        ).pack(anchor="w")
        tk.Label(
            left,
            text="Оценка качества овощей и фруктов по фотографии",
            font=("Segoe UI", 10),
            fg="#aab2c0",
            bg=DARK,
        ).pack(anchor="w")

        self.model_status = tk.Label(
            header,
            text="Модель: загрузка…",
            font=("Segoe UI", 10, "bold"),
            fg="#f0c674",
            bg=DARK,
        )
        self.model_status.pack(side="right")

    def _build_statusbar(self):
        statusbar = tk.Frame(self.root, bg="#e9ebef", padx=16, pady=6)
        statusbar.pack(fill="x", side="bottom")

        self.status_var = tk.StringVar(value="Готово")
        tk.Label(
            statusbar,
            textvariable=self.status_var,
            font=("Segoe UI", 9),
            fg="#4d5563",
            bg="#e9ebef",
            anchor="w",
        ).pack(side="left")

        self.status_progress = ttk.Progressbar(
            statusbar,
            mode="indeterminate",
            length=110,
            style="Status.Horizontal.TProgressbar",
        )

    def _build_notebook(self):
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=16, pady=(0, 8))

        self.tab_single = tk.Frame(self.notebook, bg=BG)
        self.tab_batch = tk.Frame(self.notebook, bg=BG)
        self.tab_scripts = tk.Frame(self.notebook, bg=BG)
        self.tab_gallery = tk.Frame(self.notebook, bg=BG)

        self.notebook.add(self.tab_single, text="  Одно изображение  ")
        self.notebook.add(self.tab_batch, text="  Пакетная обработка  ")
        self.notebook.add(self.tab_scripts, text="  Подготовка и обучение  ")
        self.notebook.add(self.tab_gallery, text="  Готовые изображения  ")

        self._build_single_tab(self.tab_single)
        self._build_batch_tab(self.tab_batch)
        self._build_scripts_tab(self.tab_scripts)
        self._build_gallery_tab(self.tab_gallery)

        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    def _build_single_tab(self, parent):
        toolbar = tk.Frame(parent, bg=BG, padx=16, pady=12)
        toolbar.pack(fill="x")

        self.open_btn = ttk.Button(
            toolbar,
            text="Открыть изображение",
            style="Accent.TButton",
            cursor="hand2",
            command=self.open_image,
        )
        self.open_btn.pack(side="left")

        self.save_btn = ttk.Button(
            toolbar,
            text="Сохранить результат",
            cursor="hand2",
            state="disabled",
            command=self.save_result,
        )
        self.save_btn.pack(side="left", padx=(10, 0))

        ttk.Button(
            toolbar,
            text="О программе",
            cursor="hand2",
            command=self.show_about,
        ).pack(side="left", padx=(10, 0))

        self.file_label = tk.Label(
            toolbar,
            text="Файл не выбран",
            font=("Segoe UI", 10),
            fg=MUTED,
            bg=BG,
        )
        self.file_label.pack(side="right")

        content = tk.Frame(parent, bg=BG)
        content.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        content.grid_columnconfigure(0, weight=1)
        content.grid_columnconfigure(1, weight=0)
        content.grid_rowconfigure(0, weight=1)

        preview_card = tk.Frame(
            content,
            bg="#ffffff",
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        preview_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        self.canvas = tk.Canvas(preview_card, bg=PREVIEW_BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_resize)

        self._build_single_panel(content)

    def _build_single_panel(self, parent):
        panel = tk.Frame(
            parent,
            bg="#ffffff",
            width=340,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        panel.grid(row=0, column=1, sticky="nsew")
        panel.grid_propagate(False)
        panel.pack_propagate(False)

        inner = tk.Frame(panel, bg="#ffffff", padx=18, pady=18)
        inner.pack(fill="both", expand=True)

        tk.Label(
            inner,
            text="РЕЗУЛЬТАТ",
            font=("Segoe UI", 9, "bold"),
            fg=MUTED,
            bg="#ffffff",
            anchor="w",
        ).pack(fill="x")

        self.class_label = tk.Label(
            inner,
            text="—",
            font=("Segoe UI", 24, "bold"),
            fg="#9aa0ad",
            bg="#ffffff",
            anchor="w",
            justify="left",
            wraplength=290,
        )
        self.class_label.pack(fill="x", pady=(6, 0))

        self.class_code = tk.Label(
            inner,
            text="",
            font=("Consolas", 10),
            fg=MUTED,
            bg="#ffffff",
            anchor="w",
        )
        self.class_code.pack(fill="x")

        self.conf_label = tk.Label(
            inner,
            text="Уверенность: —",
            font=("Segoe UI", 10),
            fg=MUTED,
            bg="#ffffff",
            anchor="w",
        )
        self.conf_label.pack(fill="x", pady=(10, 4))

        self.conf_bar = ttk.Progressbar(
            inner,
            maximum=100,
            style="Confidence.Horizontal.TProgressbar",
        )
        self.conf_bar.pack(fill="x")

        self.review_label = tk.Label(
            inner,
            text="Ожидание изображения",
            font=("Segoe UI", 10, "bold"),
            fg=MUTED,
            bg="#f4f5f7",
            anchor="w",
            justify="left",
            padx=10,
            pady=8,
            wraplength=290,
        )
        self.review_label.pack(fill="x", pady=(12, 0))

        ttk.Separator(inner).pack(fill="x", pady=16)

        tk.Label(
            inner,
            text="ВЕРОЯТНОСТИ ПО КЛАССАМ",
            font=("Segoe UI", 9, "bold"),
            fg=MUTED,
            bg="#ffffff",
            anchor="w",
        ).pack(fill="x")

        bar_styles = {
            "FRESH": "Fresh.Horizontal.TProgressbar",
            "MINOR_DEFECT": "Minor.Horizontal.TProgressbar",
            "SPOILED": "Spoiled.Horizontal.TProgressbar",
        }
        self.prob_rows = {}
        for class_name in CLASSES:
            row = tk.Frame(inner, bg="#ffffff")
            row.pack(fill="x", pady=(8, 0))

            top = tk.Frame(row, bg="#ffffff")
            top.pack(fill="x")
            tk.Label(
                top,
                text=CLASS_TITLES[class_name],
                font=("Segoe UI", 9),
                fg=TEXT,
                bg="#ffffff",
                anchor="w",
            ).pack(side="left")
            value_label = tk.Label(
                top,
                text="—",
                font=("Segoe UI", 9, "bold"),
                fg=MUTED,
                bg="#ffffff",
                anchor="e",
            )
            value_label.pack(side="right")

            bar = ttk.Progressbar(row, maximum=100, style=bar_styles[class_name])
            bar.pack(fill="x", pady=(3, 0))
            self.prob_rows[class_name] = (bar, value_label)

        tk.Frame(inner, bg="#ffffff").pack(fill="both", expand=True)

        tk.Label(
            inner,
            text=f"Порог ручного контроля: {int(CONFIDENCE_THRESHOLD * 100)} %",
            font=("Segoe UI", 9),
            fg=MUTED,
            bg="#ffffff",
            anchor="w",
        ).pack(fill="x")
        self.device_label = tk.Label(
            inner,
            text="Устройство: —",
            font=("Segoe UI", 9),
            fg=MUTED,
            bg="#ffffff",
            anchor="w",
        )
        self.device_label.pack(fill="x")

    def _build_batch_tab(self, parent):
        controls = tk.Frame(parent, bg=BG, padx=16, pady=12)
        controls.pack(fill="x")

        source_row = tk.Frame(controls, bg=BG)
        source_row.pack(fill="x")
        tk.Label(
            source_row,
            text="Папка:",
            font=("Segoe UI", 10, "bold"),
            fg=TEXT,
            bg=BG,
        ).pack(side="left")
        self.batch_source_var = tk.StringVar(value=str(_default_batch_dir()))
        self.batch_source_entry = ttk.Entry(
            source_row,
            textvariable=self.batch_source_var,
            font=("Segoe UI", 9),
        )
        self.batch_source_entry.pack(side="left", fill="x", expand=True, padx=(8, 8))
        ttk.Button(
            source_row,
            text="Выбрать…",
            cursor="hand2",
            command=self.choose_batch_folder,
        ).pack(side="left")

        tk.Label(
            controls,
            text=(
                "По умолчанию обрабатываются все классы из Resources/img/test "
                "(включая вложенные папки)."
            ),
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=BG,
            anchor="w",
        ).pack(fill="x", pady=(4, 0))

        actions = tk.Frame(controls, bg=BG)
        actions.pack(fill="x", pady=(10, 0))

        self.batch_recursive_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            actions,
            text="Включая вложенные папки",
            variable=self.batch_recursive_var,
        ).pack(side="left")

        self.batch_start_btn = ttk.Button(
            actions,
            text="Запустить обработку",
            style="Accent.TButton",
            cursor="hand2",
            command=self.start_batch,
        )
        self.batch_start_btn.pack(side="left", padx=(16, 0))

        self.batch_stop_btn = ttk.Button(
            actions,
            text="Остановить",
            cursor="hand2",
            state="disabled",
            command=self.stop_batch,
        )
        self.batch_stop_btn.pack(side="left", padx=(8, 0))

        ttk.Button(
            actions,
            text="Галерея результатов",
            cursor="hand2",
            command=self._show_gallery,
        ).pack(side="right")
        ttk.Button(
            actions,
            text="Открыть папку результатов",
            cursor="hand2",
            command=lambda: self._open_path(RESULTS_DIR),
        ).pack(side="right", padx=(0, 8))

        progress_row = tk.Frame(controls, bg=BG)
        progress_row.pack(fill="x", pady=(10, 0))
        self.batch_progress_label = tk.Label(
            progress_row,
            text="Изображения ещё не обработаны",
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=BG,
            anchor="w",
        )
        self.batch_progress_label.pack(fill="x")
        self.batch_progress = ttk.Progressbar(
            progress_row,
            maximum=100,
            value=0,
            style="Batch.Horizontal.TProgressbar",
        )
        self.batch_progress.pack(fill="x", pady=(4, 0))

        content = tk.Frame(parent, bg=BG)
        content.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        content.grid_columnconfigure(0, weight=1)
        content.grid_columnconfigure(1, weight=0)
        content.grid_rowconfigure(0, weight=1)

        table_card = tk.Frame(
            content,
            bg="#ffffff",
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        table_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        table_card.grid_rowconfigure(0, weight=1)
        table_card.grid_columnconfigure(0, weight=1)

        columns = ("file", "true", "predicted", "confidence", "review")
        self.batch_tree = ttk.Treeview(
            table_card,
            columns=columns,
            show="headings",
            selectmode="browse",
        )
        headings = {
            "file": "Файл",
            "true": "Истинный класс",
            "predicted": "Прогноз",
            "confidence": "Уверенность",
            "review": "Контроль",
        }
        widths = {
            "file": 260,
            "true": 120,
            "predicted": 120,
            "confidence": 95,
            "review": 125,
        }
        for column in columns:
            self.batch_tree.heading(column, text=headings[column])
            self.batch_tree.column(
                column,
                width=widths[column],
                minwidth=70,
                anchor="w" if column == "file" else "center",
                stretch=column == "file",
            )

        self.batch_tree.tag_configure("manual", background="#fff8e8")
        self.batch_tree.tag_configure("error", background="#fdecec", foreground="#a11c1c")

        tree_y = ttk.Scrollbar(table_card, orient="vertical", command=self.batch_tree.yview)
        tree_x = ttk.Scrollbar(table_card, orient="horizontal", command=self.batch_tree.xview)
        self.batch_tree.configure(
            yscrollcommand=tree_y.set,
            xscrollcommand=tree_x.set,
        )
        self.batch_tree.grid(row=0, column=0, sticky="nsew")
        tree_y.grid(row=0, column=1, sticky="ns")
        tree_x.grid(row=1, column=0, sticky="ew")
        self.batch_tree.bind("<<TreeviewSelect>>", self._on_batch_select)

        preview_card = tk.Frame(
            content,
            bg="#ffffff",
            width=360,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        preview_card.grid(row=0, column=1, sticky="nsew")
        preview_card.grid_propagate(False)
        preview_card.pack_propagate(False)

        preview_inner = tk.Frame(preview_card, bg="#ffffff", padx=14, pady=14)
        preview_inner.pack(fill="both", expand=True)

        self.batch_preview_title = tk.Label(
            preview_inner,
            text="Результат",
            font=("Segoe UI", 14, "bold"),
            fg=TEXT,
            bg="#ffffff",
            anchor="w",
        )
        self.batch_preview_title.pack(fill="x")

        self.batch_preview_canvas = tk.Canvas(
            preview_inner,
            bg=PREVIEW_BG,
            highlightthickness=0,
            height=250,
        )
        self.batch_preview_canvas.pack(fill="both", expand=True, pady=(8, 8))
        self.batch_preview_canvas.bind(
            "<Configure>",
            lambda _event: self._render_batch_preview(),
        )

        self.batch_info = tk.Label(
            preview_inner,
            text="Выберите строку, чтобы увидеть готовое изображение.",
            font=("Segoe UI", 9),
            fg=MUTED,
            bg="#ffffff",
            anchor="w",
            justify="left",
            wraplength=330,
        )
        self.batch_info.pack(fill="x")

        self.batch_open_btn = ttk.Button(
            preview_inner,
            text="Открыть изображение",
            cursor="hand2",
            state="disabled",
            command=self._open_selected_batch_image,
        )
        self.batch_open_btn.pack(anchor="w", pady=(10, 0))

    def _build_scripts_tab(self, parent):
        outer = tk.Frame(parent, bg=BG, padx=16, pady=12)
        outer.pack(fill="both", expand=True)
        outer.grid_columnconfigure(1, weight=1)
        outer.grid_rowconfigure(0, weight=1)

        controls = tk.Frame(outer, bg=BG)
        controls.grid(row=0, column=0, sticky="nsew", padx=(0, 14))

        tk.Label(
            controls,
            text="1. Исходные папки классов",
            font=("Segoe UI", 11, "bold"),
            fg=TEXT,
            bg=BG,
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            controls,
            text=(
                "Выберите по одной папке с изображениями для каждого класса. "
                "Приложение создаст Resources/raw_img и скопирует туда фотографии, "
                "исходные папки останутся без изменений."
            ),
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=BG,
            anchor="w",
            justify="left",
            wraplength=520,
        ).pack(fill="x", pady=(2, 6))

        raw_grid = tk.Frame(controls, bg=BG)
        raw_grid.pack(fill="x")
        raw_grid.grid_columnconfigure(1, weight=1)
        for row, class_name in enumerate(CLASSES):
            tk.Label(
                raw_grid,
                text=f"{class_name} · {CLASS_TITLES[class_name]}",
                font=("Segoe UI", 9, "bold"),
                fg=CLASS_COLORS[class_name],
                bg=BG,
                anchor="w",
            ).grid(row=row, column=0, sticky="w", pady=2)

            variable = self.class_folder_vars[class_name]
            variable.trace_add("write", lambda *_args: self._refresh_copy_status())
            ttk.Entry(
                raw_grid,
                textvariable=variable,
                font=("Segoe UI", 9),
                width=18,
            ).grid(row=row, column=1, sticky="ew", padx=(8, 8), pady=2)

            ttk.Button(
                raw_grid,
                text="Выбрать…",
                cursor="hand2",
                command=lambda name=class_name: self._choose_class_folder(name),
            ).grid(row=row, column=2, pady=2)

        copy_actions = tk.Frame(controls, bg=BG)
        copy_actions.pack(fill="x", pady=(8, 0))

        self.copy_btn = ttk.Button(
            copy_actions,
            text="Скопировать в raw_img",
            style="Accent.TButton",
            cursor="hand2",
            command=self.start_dataset_copy,
        )
        self.copy_btn.pack(side="left")

        self.copy_stop_btn = ttk.Button(
            copy_actions,
            text="Остановить",
            cursor="hand2",
            state="disabled",
            command=self.stop_dataset_copy,
        )
        self.copy_stop_btn.pack(side="left", padx=(8, 0))

        ttk.Button(
            copy_actions,
            text="Открыть raw_img",
            cursor="hand2",
            command=lambda: self._open_path(RAW_DATA_DIR),
        ).pack(side="left", padx=(8, 0))

        self.copy_autorun_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            controls,
            text="После копирования запустить prepare_data.py",
            variable=self.copy_autorun_var,
        ).pack(anchor="w", pady=(6, 0))

        copy_status_row = tk.Frame(controls, bg=BG)
        copy_status_row.pack(fill="x", pady=(4, 0))
        self.copy_status_var = tk.StringVar(value="Выберите папки для трёх классов")
        tk.Label(
            copy_status_row,
            textvariable=self.copy_status_var,
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=BG,
            anchor="w",
            justify="left",
            wraplength=520,
        ).pack(fill="x")
        self.copy_progress = ttk.Progressbar(
            copy_status_row,
            maximum=100,
            value=0,
            style="Batch.Horizontal.TProgressbar",
        )

        ttk.Separator(controls).pack(fill="x", pady=10)

        tk.Label(
            controls,
            text="2. Запуск скриптов проекта",
            font=("Segoe UI", 11, "bold"),
            fg=TEXT,
            bg=BG,
            anchor="w",
        ).pack(fill="x")
        tk.Label(
            controls,
            text=(
                "Подготовить данные  →  Обучить модель  →  Инференс по тесту.\n"
                "Скрипты запускаются с теми же путями, что описаны в README."
            ),
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=BG,
            anchor="w",
            justify="left",
            wraplength=520,
        ).pack(fill="x", pady=(2, 8))

        actions = tk.Frame(controls, bg=BG)
        actions.pack(fill="x")

        self.prepare_btn = ttk.Button(
            actions,
            text="Подготовить данные",
            cursor="hand2",
            command=lambda: self._run_script(PREPARE_SCRIPT, "Подготовка данных"),
        )
        self.prepare_btn.pack(side="left")

        self.train_btn = ttk.Button(
            actions,
            text="Обучить модель",
            style="Accent.TButton",
            cursor="hand2",
            command=lambda: self._run_script(TRAIN_SCRIPT, "Обучение модели"),
        )
        self.train_btn.pack(side="left", padx=(8, 0))

        self.inference_btn = ttk.Button(
            actions,
            text="Инференс по тесту",
            cursor="hand2",
            command=lambda: self._run_script(INFERENCE_SCRIPT, "Инференс по тесту"),
        )
        self.inference_btn.pack(side="left", padx=(8, 0))

        self.script_stop_btn = ttk.Button(
            actions,
            text="Остановить",
            cursor="hand2",
            state="disabled",
            command=self.stop_script,
        )
        self.script_stop_btn.pack(side="left", padx=(8, 0))

        status_row = tk.Frame(controls, bg=BG)
        status_row.pack(fill="x", pady=(8, 0))
        self.script_status_var = tk.StringVar(value="Скрипты ещё не запускались")
        tk.Label(
            status_row,
            textvariable=self.script_status_var,
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=BG,
            anchor="w",
            justify="left",
            wraplength=520,
        ).pack(fill="x")
        self.script_progress = ttk.Progressbar(
            status_row,
            mode="indeterminate",
            style="Batch.Horizontal.TProgressbar",
        )

        log_actions = tk.Frame(controls, bg=BG)
        log_actions.pack(fill="x", pady=(8, 0))
        self.clear_log_btn = ttk.Button(
            log_actions,
            text="Очистить журнал",
            cursor="hand2",
            command=self.clear_script_log,
        )
        self.clear_log_btn.pack(side="left")
        ttk.Button(
            log_actions,
            text="Открыть README",
            cursor="hand2",
            command=lambda: self._open_path(BASE_DIR / "README_RUS.md"),
        ).pack(side="left", padx=(8, 0))

        log_card = tk.Frame(
            outer,
            bg="#151922",
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        log_card.grid(row=0, column=1, sticky="nsew")

        self.script_log = tk.Text(
            log_card,
            bg="#151922",
            fg="#d8dee9",
            insertbackground="#d8dee9",
            selectbackground="#3b4252",
            font=("Consolas", 9),
            wrap="word",
            state="disabled",
            padx=10,
            pady=10,
            relief="flat",
        )
        log_scroll = ttk.Scrollbar(
            log_card,
            orient="vertical",
            command=self.script_log.yview,
        )
        self.script_log.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side="right", fill="y")
        self.script_log.pack(side="left", fill="both", expand=True)

        self._append_log(
            "Журнал выполнения скриптов.\n"
            "Здесь появятся сообщения prepare_data.py, train.py и inference.py.\n"
        )

    # ------------------------------------------- Папки классов и raw_img --
    def _choose_class_folder(self, class_name):
        initial_text = self.class_folder_vars[class_name].get().strip()
        initial = Path(initial_text) if initial_text else BASE_DIR
        if not initial.is_dir():
            initial = BASE_DIR

        folder = filedialog.askdirectory(
            parent=self.root,
            title=f"Папка класса {class_name} ({CLASS_TITLES[class_name]})",
            initialdir=str(initial),
        )
        if folder:
            self.class_folder_vars[class_name].set(folder)

    def _refresh_copy_status(self):
        if self._dataset_running:
            return

        chosen = sum(
            1
            for variable in self.class_folder_vars.values()
            if variable.get().strip()
        )
        if chosen == 0:
            self.copy_status_var.set("Выберите папки для трёх классов")
        elif chosen < len(CLASSES):
            self.copy_status_var.set(f"Выбрано папок: {chosen} из {len(CLASSES)}")
        else:
            self.copy_status_var.set("Все три папки выбраны")

    @staticmethod
    def _collect_images_from_folder(folder):
        return sorted(
            path
            for path in Path(folder).rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

    @staticmethod
    def _unique_destination(destination_dir, file_name):
        source_name = Path(file_name)
        candidate = destination_dir / source_name.name
        counter = 1
        while candidate.exists():
            candidate = destination_dir / (
                f"{source_name.stem}_{counter}{source_name.suffix}"
            )
            counter += 1
        return candidate

    def start_dataset_copy(self):
        if (
            self._dataset_running
            or self._script_running
            or self._busy
            or self._batch_running
        ):
            return

        sources = {}
        problems = []
        for class_name in CLASSES:
            text = self.class_folder_vars[class_name].get().strip()
            if not text:
                problems.append(f"{class_name}: папка не выбрана")
                continue

            folder = Path(text)
            if not folder.is_dir():
                problems.append(f"{class_name}: папка не найдена — {folder}")
                continue

            try:
                folder.resolve().relative_to(RAW_DATA_DIR.resolve())
                problems.append(
                    f"{class_name}: папка уже находится внутри raw_img"
                )
                continue
            except ValueError:
                pass

            images = self._collect_images_from_folder(folder)
            if not images:
                problems.append(f"{class_name}: нет поддерживаемых изображений")
                continue

            sources[class_name] = (folder, images)

        if problems:
            messagebox.showwarning(
                "Проверьте папки классов",
                "\n".join(problems),
                parent=self.root,
            )
            return

        total = sum(len(images) for _folder, images in sources.values())
        if total == 0:
            messagebox.showinfo(
                "Нет изображений",
                "В выбранных папках не найдено поддерживаемых изображений.",
                parent=self.root,
            )
            return

        cancel_event = threading.Event()
        self._dataset_cancel = cancel_event
        self._dataset_running = True
        self._update_action_states()

        self.copy_progress.configure(maximum=max(total, 1), value=0)
        self.copy_progress.pack(fill="x", pady=(4, 0))
        self.copy_status_var.set(f"Копирование 0 из {total}…")
        self.status_var.set(f"Копирование изображений в raw_img: 0/{total}")

        self._append_log(
            f"\n{'=' * 70}\n"
            f"Копирование изображений в {RAW_DATA_DIR}\n"
            f"{'=' * 70}\n"
        )
        for class_name in CLASSES:
            folder, images = sources[class_name]
            self._append_log(
                f"{class_name}: {folder} → {RAW_DATA_DIR / class_name} "
                f"({len(images)} шт.)\n"
            )

        threading.Thread(
            target=self._copy_worker,
            args=(sources, total, cancel_event, self.copy_autorun_var.get()),
            daemon=True,
        ).start()

    def stop_dataset_copy(self):
        if self._dataset_running and self._dataset_cancel is not None:
            self._dataset_cancel.set()
            self.copy_stop_btn.configure(state="disabled")
            self.copy_status_var.set("Останавливаем копирование…")
            self.status_var.set("Останавливаем копирование…")

    def _copy_worker(self, sources, total, cancel_event, auto_run):
        copied = 0
        index = 0
        errors = []

        try:
            for class_name in CLASSES:
                (RAW_DATA_DIR / class_name).mkdir(parents=True, exist_ok=True)

            for class_name in CLASSES:
                _folder, images = sources[class_name]
                destination_dir = RAW_DATA_DIR / class_name
                for source_path in images:
                    if cancel_event.is_set():
                        break

                    index += 1
                    try:
                        destination = self._unique_destination(
                            destination_dir,
                            source_path.name,
                        )
                        shutil.copy2(str(source_path), str(destination))
                        copied += 1
                    except Exception as exc:
                        errors.append(f"{class_name}/{source_path.name}: {exc}")

                    self._call_ui(
                        self._dataset_progress,
                        index,
                        total,
                        class_name,
                        source_path.name,
                    )

                if cancel_event.is_set():
                    break
        except Exception as exc:
            self._call_ui(
                self._dataset_finished,
                copied,
                total,
                errors,
                True,
                str(exc),
                auto_run,
            )
            return

        self._call_ui(
            self._dataset_finished,
            copied,
            total,
            errors,
            cancel_event.is_set(),
            None,
            auto_run,
        )

    def _dataset_progress(self, index, total, class_name, file_name):
        self.copy_progress.configure(maximum=max(total, 1), value=index)
        self.copy_status_var.set(
            f"Копирование {index} из {total}: "
            f"{class_name}/{self._truncate(file_name, 36)}"
        )
        self.status_var.set(f"Копирование в raw_img: {index}/{total}")

        if index % 25 == 0 or index == total:
            self._append_log(
                f"[GUI] Скопировано {index} из {total} "
                f"(последний: {class_name}/{file_name}).\n"
            )

    def _dataset_finished(self, copied, total, errors, cancelled, fatal, auto_run):
        self._dataset_cancel = None
        self._dataset_running = False
        self.copy_progress.pack_forget()
        self._update_action_states()

        if fatal:
            self.copy_status_var.set("Копирование не выполнено")
            self.status_var.set("Копирование не выполнено")
            self._append_log(f"\n[GUI] Ошибка копирования: {fatal}\n")
            messagebox.showerror("Ошибка копирования", fatal, parent=self.root)
            return

        error_suffix = f", ошибок: {len(errors)}" if errors else ""

        if cancelled:
            self.copy_status_var.set(
                f"Копирование остановлено: {copied} из {total}"
            )
            self.status_var.set(
                f"Копирование остановлено: скопировано {copied} изображений"
            )
            self._append_log(
                f"\n[GUI] Копирование остановлено. "
                f"Скопировано {copied} из {total}{error_suffix}.\n"
            )
            return

        self.copy_status_var.set(
            f"Скопировано {copied} изображений в raw_img{error_suffix}"
        )
        self.status_var.set(
            f"Готово: скопировано {copied} изображений в raw_img"
        )
        self._append_log(
            f"\n[GUI] Скопировано {copied} из {total} изображений "
            f"в {RAW_DATA_DIR}{error_suffix}.\n"
        )

        if errors:
            for line in errors[:20]:
                self._append_log(f"[GUI] Ошибка: {line}\n")
            if len(errors) > 20:
                self._append_log(
                    f"[GUI] … и ещё {len(errors) - 20} ошибок.\n"
                )

        messagebox.showinfo(
            "Готово",
            f"Скопировано {copied} изображений в:\n{RAW_DATA_DIR}",
            parent=self.root,
        )

        if auto_run and copied > 0:
            self._run_script(PREPARE_SCRIPT, "Подготовка данных")

    def _build_gallery_tab(self, parent):
        toolbar = tk.Frame(parent, bg=BG, padx=16, pady=12)
        toolbar.pack(fill="x")

        ttk.Button(
            toolbar,
            text="Обновить",
            cursor="hand2",
            command=lambda: self.refresh_gallery(force=True),
        ).pack(side="left")
        ttk.Button(
            toolbar,
            text="Открыть папку результатов",
            cursor="hand2",
            command=lambda: self._open_path(RESULTS_DIR),
        ).pack(side="left", padx=(10, 0))

        self.gallery_count_label = tk.Label(
            toolbar,
            text="",
            font=("Segoe UI", 9),
            fg=MUTED,
            bg=BG,
        )
        self.gallery_count_label.pack(side="right")

        content = tk.Frame(parent, bg=BG)
        content.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        content.grid_columnconfigure(0, weight=1)
        content.grid_columnconfigure(1, weight=0)
        content.grid_rowconfigure(0, weight=1)

        gallery_card = tk.Frame(
            content,
            bg="#ffffff",
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        gallery_card.grid(row=0, column=0, sticky="nsew", padx=(0, 14))
        gallery_card.grid_rowconfigure(0, weight=1)
        gallery_card.grid_columnconfigure(0, weight=1)

        self.gallery_canvas = tk.Canvas(
            gallery_card,
            bg="#ffffff",
            highlightthickness=0,
        )
        gallery_scroll = ttk.Scrollbar(
            gallery_card,
            orient="vertical",
            command=self.gallery_canvas.yview,
        )
        self.gallery_canvas.configure(yscrollcommand=gallery_scroll.set)
        self.gallery_canvas.grid(row=0, column=0, sticky="nsew")
        gallery_scroll.grid(row=0, column=1, sticky="ns")

        self.gallery_inner = tk.Frame(self.gallery_canvas, bg="#ffffff")
        self.gallery_window = self.gallery_canvas.create_window(
            (0, 0),
            window=self.gallery_inner,
            anchor="nw",
        )
        self.gallery_inner.bind("<Configure>", self._on_gallery_inner_configure)
        self.gallery_canvas.bind("<Configure>", self._on_gallery_canvas_configure)
        for column in range(GALLERY_COLUMNS):
            self.gallery_inner.grid_columnconfigure(column, weight=1)

        preview_card = tk.Frame(
            content,
            bg="#ffffff",
            width=360,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        preview_card.grid(row=0, column=1, sticky="nsew")
        preview_card.grid_propagate(False)
        preview_card.pack_propagate(False)

        preview_inner = tk.Frame(preview_card, bg="#ffffff", padx=14, pady=14)
        preview_inner.pack(fill="both", expand=True)

        tk.Label(
            preview_inner,
            text="ПРОСМОТР",
            font=("Segoe UI", 9, "bold"),
            fg=MUTED,
            bg="#ffffff",
            anchor="w",
        ).pack(fill="x")

        self.gallery_preview_canvas = tk.Canvas(
            preview_inner,
            bg=PREVIEW_BG,
            highlightthickness=0,
            height=250,
        )
        self.gallery_preview_canvas.pack(fill="both", expand=True, pady=(8, 8))
        self.gallery_preview_canvas.bind(
            "<Configure>",
            lambda _event: self._render_gallery_preview(),
        )

        self.gallery_info_label = tk.Label(
            preview_inner,
            text="Выберите изображение в галерее.",
            font=("Segoe UI", 9),
            fg=MUTED,
            bg="#ffffff",
            anchor="w",
            justify="left",
            wraplength=330,
        )
        self.gallery_info_label.pack(fill="x")

        self.gallery_open_btn = ttk.Button(
            preview_inner,
            text="Открыть изображение",
            cursor="hand2",
            state="disabled",
            command=self._open_selected_gallery_image,
        )
        self.gallery_open_btn.pack(anchor="w", pady=(10, 0))

    def _bind_shortcuts(self):
        self.root.bind("<Control-o>", lambda _event: self.open_image())
        self.root.bind("<Control-s>", lambda _event: self.save_result())
        self.root.bind("<F1>", lambda _event: self.show_about())

    def _on_tab_changed(self, _event=None):
        try:
            selected = self.notebook.select()
            widget = self.notebook.nametowidget(selected) if selected else None
        except tk.TclError:
            return

        if widget is self.tab_gallery:
            self.root.bind_all("<MouseWheel>", self._on_gallery_wheel)
            self.root.bind_all("<Button-4>", self._on_gallery_wheel)
            self.root.bind_all("<Button-5>", self._on_gallery_wheel)
            if self._gallery_dirty or not self._gallery_items:
                self.refresh_gallery()
        else:
            self.root.unbind_all("<MouseWheel>")
            self.root.unbind_all("<Button-4>")
            self.root.unbind_all("<Button-5>")

    # ------------------------------------------------------------- Модель --
    def _start_model_loading(self):
        threading.Thread(target=self._load_model_worker, daemon=True).start()

    def _load_model_worker(self):
        try:
            _, device = self._load_model_blocking()
            device_name = str(device).upper()
            self._call_ui(self._set_model_status, f"Модель загружена · {device_name}", "#7bd88f")
            self._call_ui(self.device_label.configure, text=f"Устройство: {device_name}")
            if not self._busy and not self._batch_running:
                self._call_ui(self.status_var.set, "Готово")
        except Exception as exc:
            self._call_ui(self._set_model_status, "Модель не загружена", "#ff9b9b")
            self._call_ui(self.status_var.set, f"Модель не загружена: {exc}")

    def _load_model_blocking(self):
        with self._model_lock:
            if self._model is not None:
                return self._model, self._device

            if not MODEL_PATH.exists():
                raise FileNotFoundError(
                    f"Не найдены веса модели:\n{MODEL_PATH}\n\n"
                    "Сначала обучите модель: python Resources/code/train.py"
                )

            try:
                import torch
                from model import build_model
            except ImportError as exc:
                raise RuntimeError(
                    "Не установлены зависимости для инференса.\n"
                    "Установите их: pip install -r requirements.txt"
                ) from exc

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = build_model(len(CLASSES))
            state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()

            self._model = model
            self._device = device
            return model, device

    # ----------------------------------------------------------- Инференс --
    def _predict_worker(self, image, request_id):
        try:
            model, device = self._load_model_blocking()

            import torch

            from dataset import val_transform

            rgb = np.asarray(image)
            tensor = val_transform(image=rgb)["image"].unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(tensor)
                probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()

            best_idx = max(range(len(probabilities)), key=probabilities.__getitem__)
            self._call_ui(
                self._show_result,
                request_id,
                CLASSES[best_idx],
                float(probabilities[best_idx]),
                probabilities,
            )
        except Exception as exc:
            self._call_ui(self._show_error, request_id, str(exc))

    def _show_result(self, request_id, predicted, confidence, probabilities):
        if request_id != self._request_id:
            return

        self._result = {
            "class": predicted,
            "confidence": confidence,
            "probabilities": probabilities,
        }

        self.class_label.configure(
            text=CLASS_TITLES[predicted],
            fg=CLASS_COLORS[predicted],
        )
        self.class_code.configure(text=predicted)
        self.conf_label.configure(text=f"Уверенность: {confidence * 100:.1f} %")
        self.conf_bar["value"] = confidence * 100

        if confidence < CONFIDENCE_THRESHOLD:
            self.review_label.configure(
                text="⚠ Требуется ручной контроль [MANUAL_REVIEW]",
                fg="#9a5b00",
                bg="#fff3dc",
            )
        else:
            self.review_label.configure(
                text="✓ Автоматическая оценка",
                fg="#1e7a37",
                bg="#e8f6ec",
            )

        for index, class_name in enumerate(CLASSES):
            percent = probabilities[index] * 100
            bar, value_label = self.prob_rows[class_name]
            bar["value"] = percent
            value_label.configure(text=f"{percent:.1f} %")

        self._set_busy(False)
        if self._image_path is not None:
            self.status_var.set(f"Готово · {self._image_path.name}")

    def _show_error(self, request_id, message):
        if request_id != self._request_id:
            return

        self._set_busy(False)
        self.status_var.set("Не удалось выполнить анализ")
        messagebox.showerror("Ошибка анализа", message, parent=self.root)

    # --------------------------------------------------------- Изображение --
    def open_image(self):
        if (
            self._busy
            or self._batch_running
            or self._script_running
            or self._dataset_running
        ):
            return

        path = filedialog.askopenfilename(
            parent=self.root,
            title="Выберите изображение",
            filetypes=[
                ("Изображения", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("Все файлы", "*.*"),
            ],
        )
        if not path:
            return

        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
        except Exception as exc:
            messagebox.showerror(
                "Ошибка",
                f"Не удалось открыть изображение:\n{exc}",
                parent=self.root,
            )
            return

        self._image = image
        self._image_path = Path(path)
        self._result = None
        self._request_id += 1

        self.file_label.configure(text=self._truncate(self._image_path.name, 42))
        self._reset_result()
        self._render_preview()
        self._set_busy(True, "Анализ изображения…")

        threading.Thread(
            target=self._predict_worker,
            args=(image.copy(), self._request_id),
            daemon=True,
        ).start()

    def save_result(self):
        if self._result is None or self._image is None or self._image_path is None:
            return

        try:
            annotated = self._annotate(
                self._image,
                self._result["class"],
                self._result["confidence"],
            )
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = RESULTS_DIR / f"gui_{self._image_path.stem}_{timestamp}.jpg"

            success, encoded = cv2.imencode(
                ".jpg",
                annotated,
                [int(cv2.IMWRITE_JPEG_QUALITY), 95],
            )
            if not success:
                raise RuntimeError("Не удалось закодировать изображение в JPEG.")
            encoded.tofile(str(output_path))
        except Exception as exc:
            messagebox.showerror("Ошибка сохранения", str(exc), parent=self.root)
            return

        self._gallery_dirty = True
        self.status_var.set(f"Сохранено: {output_path}")
        messagebox.showinfo(
            "Результат сохранён",
            f"Файл:\n{output_path}",
            parent=self.root,
        )

    def _annotate(self, image, predicted, confidence):
        """Рисует плашку с классом и уверенностью, как в inference.py."""
        img_bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        label = predicted
        if confidence < CONFIDENCE_THRESHOLD:
            label += " [MANUAL_REVIEW]"
        text = f"{label}: {confidence:.2f}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        color = CLASS_COLORS_BGR[predicted]

        _, width = img_bgr.shape[:2]
        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )
        max_text_width = width - 20
        if text_width > max_text_width:
            font_scale *= max_text_width / text_width
            if font_scale < 0.5:
                thickness = 1
            (text_width, text_height), baseline = cv2.getTextSize(
                text, font, font_scale, thickness
            )

        cv2.rectangle(
            img_bgr,
            (10, 10),
            (10 + text_width, 10 + text_height + baseline),
            (0, 0, 0),
            cv2.FILLED,
        )
        cv2.putText(
            img_bgr,
            text,
            (10, 10 + text_height),
            font,
            font_scale,
            color,
            thickness,
        )
        return img_bgr

    # -------------------------------------------------------------- Прочее --
    def _on_canvas_resize(self, event):
        size = (event.width, event.height)
        if size == self._preview_size:
            return
        self._preview_size = size
        self._render_preview()

    def _render_preview(self):
        self.canvas.delete("all")
        width = max(self.canvas.winfo_width(), 1)
        height = max(self.canvas.winfo_height(), 1)

        if self._image is None:
            self.canvas.create_text(
                width / 2,
                height / 2 - 12,
                text="Откройте изображение для анализа",
                fill="#8a93a5",
                font=("Segoe UI", 13),
            )
            self.canvas.create_text(
                width / 2,
                height / 2 + 16,
                text="Ctrl+O или кнопка «Открыть изображение»",
                fill="#5b6270",
                font=("Segoe UI", 10),
            )
            return

        scale = min(
            (width - 32) / self._image.width,
            (height - 32) / self._image.height,
            1.0,
        )
        size = (
            max(1, int(self._image.width * scale)),
            max(1, int(self._image.height * scale)),
        )
        resized = self._image.resize(size, Image.Resampling.LANCZOS)
        self._photo = ImageTk.PhotoImage(resized)
        self.canvas.create_image(width / 2, height / 2, image=self._photo)

    def _reset_result(self):
        self.class_label.configure(text="—", fg="#9aa0ad")
        self.class_code.configure(text="")
        self.conf_label.configure(text="Уверенность: —")
        self.conf_bar["value"] = 0
        self.review_label.configure(
            text="Ожидание изображения",
            fg=MUTED,
            bg="#f4f5f7",
        )
        for bar, value_label in self.prob_rows.values():
            bar["value"] = 0
            value_label.configure(text="—")

    def _set_busy(self, busy, status_text=None):
        self._busy = busy
        self._update_action_states()

        if busy:
            self.status_var.set(status_text or "Работа…")
            self.status_progress.pack(side="right")
            self.status_progress.start(12)
        else:
            self.status_progress.stop()
            self.status_progress.pack_forget()

    def _update_action_states(self):
        idle = (
            not self._busy
            and not self._batch_running
            and not self._script_running
            and not self._dataset_running
        )
        self.open_btn.configure(state="normal" if idle else "disabled")
        self.save_btn.configure(
            state="normal" if (self._result is not None and not self._busy) else "disabled"
        )
        self.batch_start_btn.configure(state="normal" if idle else "disabled")
        self.batch_stop_btn.configure(
            state="normal" if self._batch_running else "disabled"
        )

        for button in (self.prepare_btn, self.train_btn, self.inference_btn):
            button.configure(state="normal" if idle else "disabled")
        self.script_stop_btn.configure(
            state="normal" if self._script_running else "disabled"
        )

        self.copy_btn.configure(state="normal" if idle else "disabled")
        self.copy_stop_btn.configure(
            state="normal" if self._dataset_running else "disabled"
        )

    def _set_model_status(self, text, color):
        self.model_status.configure(text=text, fg=color)

    def _call_ui(self, callback, *args, **kwargs):
        """Передаёт обновление интерфейса в главный поток через очередь."""
        self._ui_queue.put((callback, args, kwargs))

    def _process_ui_queue(self):
        try:
            while True:
                callback, args, kwargs = self._ui_queue.get_nowait()
                try:
                    callback(*args, **kwargs)
                except Exception as exc:
                    print(f"UI callback error: {exc}", file=sys.stderr)
        except queue.Empty:
            pass

        try:
            self.root.after(30, self._process_ui_queue)
        except (RuntimeError, tk.TclError):
            # Окно уже закрыто.
            pass

    @staticmethod
    def _truncate(text, limit):
        return text if len(text) <= limit else text[: limit - 1] + "…"

    @staticmethod
    def _safe_stem(name):
        cleaned = re.sub(r"[^\w\-]+", "_", name, flags=re.UNICODE).strip("_")
        return (cleaned or "image")[:60]

    def show_about(self):
        messagebox.showinfo(
            "О программе",
            "Контроль свежести овощей и фруктов\n\n"
            "Модель: MobileNetV3-Small\n"
            f"Классы: {', '.join(CLASSES)}\n"
            f"Порог ручного контроля: {int(CONFIDENCE_THRESHOLD * 100)} %\n\n"
            "Вкладки:\n"
            "• одно изображение;\n"
            "• пакетная обработка папки;\n"
            "• подготовка данных и обучение;\n"
            "• просмотр готовых изображений.\n\n"
            f"Веса: {MODEL_PATH}\n\n"
            "Запуск: python Resources/code/gui.py",
            parent=self.root,
        )

    # ------------------------------------------- Подготовка и обучение --
    def _run_script(self, script_path, title):
        if (
            self._script_running
            or self._busy
            or self._batch_running
            or self._dataset_running
        ):
            return

        script_path = Path(script_path)
        if not script_path.is_file():
            messagebox.showerror(
                "Скрипт не найден",
                f"Файл не найден:\n{script_path}",
                parent=self.root,
            )
            return

        if script_path == PREPARE_SCRIPT:
            # prepare_data.py при отсутствии Resources/img только создаёт её
            # и завершается, поэтому готовим папку заранее.
            try:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                messagebox.showerror(
                    "Ошибка",
                    f"Не удалось создать папку:\n{DATA_DIR}\n\n{exc}",
                    parent=self.root,
                )
                return

        self._script_running = True
        self._script_process = None
        self._script_stop_requested = False
        self._update_action_states()

        self._append_log(f"\n{'=' * 70}\n{title}\n{'=' * 70}\n")
        self._append_log(f"$ {sys.executable} {script_path}\n")
        self.script_status_var.set(f"Выполняется: {title}")
        self.status_var.set(f"Выполняется: {title}")
        self.script_progress.pack(fill="x", pady=(4, 0))
        self.script_progress.start(12)

        threading.Thread(
            target=self._script_worker,
            args=(script_path, title),
            daemon=True,
        ).start()

    def stop_script(self):
        if not self._script_running:
            return

        self._script_stop_requested = True
        self.script_stop_btn.configure(state="disabled")
        self._append_log("\n[GUI] Останавливаем процесс…\n")

        process = self._script_process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except Exception:
                pass
            self.root.after(3000, lambda: self._force_kill_script(process))

    def _force_kill_script(self, process):
        if process.poll() is None:
            try:
                process.kill()
            except Exception:
                pass

    def _script_worker(self, script_path, title):
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"

        creationflags = 0
        if sys.platform == "win32":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        try:
            process = subprocess.Popen(
                [sys.executable, str(script_path)],
                cwd=str(BASE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creationflags,
            )
        except Exception as exc:
            self._call_ui(self._script_finished, title, script_path, -1, str(exc))
            return

        self._script_process = process
        if self._script_stop_requested:
            try:
                process.terminate()
            except Exception:
                pass

        try:
            if process.stdout is not None:
                for line in process.stdout:
                    self._call_ui(self._append_log, line)
                process.stdout.close()
            return_code = process.wait()
            error = None
        except Exception as exc:
            return_code = -1
            error = str(exc)

        self._call_ui(
            self._script_finished,
            title,
            script_path,
            return_code,
            error,
        )

    def _script_finished(self, title, script_path, return_code, error):
        self._script_running = False
        self._script_process = None
        self._update_action_states()

        self.script_progress.stop()
        self.script_progress.pack_forget()

        if self._script_stop_requested:
            self.script_status_var.set(f"Остановлено: {title}")
            self.status_var.set(f"Скрипт остановлен: {title}")
            self._append_log("\n[GUI] Процесс остановлен пользователем.\n")
        elif error:
            self.script_status_var.set(f"Ошибка запуска: {title}")
            self.status_var.set(f"Ошибка запуска: {title}")
            self._append_log(f"\n[GUI] Не удалось запустить процесс:\n{error}\n")
        elif return_code == 0:
            self.script_status_var.set(f"Готово: {title}")
            self.status_var.set(f"Готово: {title}")
            self._append_log(f"\n[GUI] {title} завершён успешно.\n")
            if script_path == TRAIN_SCRIPT:
                self._reload_model_after_training()
            if script_path in (TRAIN_SCRIPT, INFERENCE_SCRIPT):
                self._gallery_dirty = True
        else:
            self.script_status_var.set(
                f"Процесс завершён с кодом {return_code}: {title}"
            )
            self.status_var.set(
                f"Процесс завершён с кодом {return_code}: {title}"
            )
            self._append_log(
                f"\n[GUI] Процесс завершён с кодом {return_code}.\n"
            )

        self._script_stop_requested = False

    def _reload_model_after_training(self):
        with self._model_lock:
            self._model = None
            self._device = None
        self._set_model_status("Модель: загрузка…", "#f0c674")
        self._append_log("[GUI] Перезагружаем обученную модель…\n")
        threading.Thread(target=self._load_model_worker, daemon=True).start()

    def _append_log(self, text):
        if not hasattr(self, "script_log"):
            return
        self.script_log.configure(state="normal")
        self.script_log.insert("end", text)
        self.script_log.see("end")
        self.script_log.configure(state="disabled")

    def clear_script_log(self):
        self.script_log.configure(state="normal")
        self.script_log.delete("1.0", "end")
        self.script_log.configure(state="disabled")

    # -------------------------------------------------- Пакетная обработка --
    def choose_batch_folder(self):
        initial = Path(self.batch_source_var.get().strip())
        if not initial.is_dir():
            initial = _default_batch_dir()
        folder = filedialog.askdirectory(
            parent=self.root,
            title="Выберите папку с изображениями",
            initialdir=str(initial),
        )
        if folder:
            self.batch_source_var.set(folder)

    def _collect_images(self, source, recursive):
        iterator = source.rglob("*") if recursive else source.glob("*")
        images = []
        for path in iterator:
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                path.relative_to(RESULTS_DIR)
                continue
            except ValueError:
                pass
            images.append(path)
        return sorted(images)

    @staticmethod
    def _infer_true_class(path):
        for part in path.parts:
            if part in CLASSES:
                return part
        return ""

    @staticmethod
    def _relative_name(path, source):
        try:
            return str(path.relative_to(source))
        except ValueError:
            return path.name

    def start_batch(self):
        if (
            self._batch_running
            or self._busy
            or self._script_running
            or self._dataset_running
        ):
            return

        source_text = self.batch_source_var.get().strip()
        if not source_text:
            messagebox.showwarning("Папка не выбрана", "Укажите папку с изображениями.", parent=self.root)
            return

        source = Path(source_text)
        if not source.is_dir():
            messagebox.showerror(
                "Папка не найдена",
                f"Путь не существует или не является папкой:\n{source}",
                parent=self.root,
            )
            return

        images = self._collect_images(source, self.batch_recursive_var.get())
        if not images:
            messagebox.showinfo(
                "Нет изображений",
                "В выбранной папке не найдено поддерживаемых изображений.",
                parent=self.root,
            )
            return

        for item in self.batch_tree.get_children():
            self.batch_tree.delete(item)
        self._batch_records = []
        self._batch_by_iid = {}
        self._batch_selected_record = None
        self._batch_preview_image = None
        self._render_batch_preview()
        self.batch_preview_title.configure(text="Результат", fg=TEXT)
        self.batch_info.configure(text="Выберите строку, чтобы увидеть готовое изображение.")
        self.batch_open_btn.configure(state="disabled")

        self.batch_progress.configure(maximum=len(images), value=0)
        self.batch_progress_label.configure(text=f"Обработано 0 из {len(images)}")

        cancel_event = threading.Event()
        self._batch_cancel = cancel_event
        self._set_batch_running(True)
        self.status_var.set(f"Пакетная обработка: 0/{len(images)}")

        threading.Thread(
            target=self._batch_worker,
            args=(images, source, cancel_event),
            daemon=True,
        ).start()

    def stop_batch(self):
        if self._batch_running and self._batch_cancel is not None:
            self._batch_cancel.set()
            self.batch_stop_btn.configure(state="disabled")
            self.status_var.set("Останавливаем обработку…")

    def _set_batch_running(self, running):
        self._batch_running = running
        self._update_action_states()

    def _batch_worker(self, images, source, cancel_event):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        total = len(images)

        try:
            model, device = self._load_model_blocking()

            import torch

            from dataset import val_transform
        except Exception as exc:
            self._call_ui(self._batch_failed, str(exc))
            return

        try:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            self._call_ui(
                self._batch_failed,
                f"Не удалось создать папку результатов:\n{exc}",
            )
            return

        records = []

        for index, path in enumerate(images, 1):
            if cancel_event.is_set():
                break

            relative = self._relative_name(path, source)
            try:
                with Image.open(path) as source_image:
                    image = source_image.convert("RGB")

                tensor = val_transform(image=np.asarray(image))["image"].unsqueeze(0).to(device)
                with torch.no_grad():
                    logits = model(tensor)
                    probabilities = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()

                best_idx = max(range(len(probabilities)), key=probabilities.__getitem__)
                predicted = CLASSES[best_idx]
                confidence = float(probabilities[best_idx])

                annotated = self._annotate(image, predicted, confidence)
                output_path = (
                    RESULTS_DIR
                    / f"batch_{timestamp}_{index:04d}_{self._safe_stem(path.stem)}.jpg"
                )
                success, encoded = cv2.imencode(
                    ".jpg",
                    annotated,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 95],
                )
                if not success:
                    raise RuntimeError("Не удалось закодировать изображение в JPEG.")
                encoded.tofile(str(output_path))

                record = {
                    "file_name": path.name,
                    "relative_path": relative,
                    "source_path": str(path),
                    "true_class": self._infer_true_class(path),
                    "predicted_class": predicted,
                    "confidence": round(confidence, 4),
                    "manual_review": confidence < CONFIDENCE_THRESHOLD,
                    "result_image": str(output_path),
                }
                records.append(record)
                self._call_ui(self._batch_add_record, record, index, total)
            except Exception as exc:
                record = {
                    "file_name": path.name,
                    "relative_path": relative,
                    "source_path": str(path),
                    "true_class": self._infer_true_class(path),
                    "predicted_class": None,
                    "confidence": None,
                    "manual_review": False,
                    "result_image": None,
                    "error": str(exc),
                }
                records.append(record)
                self._call_ui(self._batch_add_record, record, index, total)

        self._call_ui(
            self._batch_finished,
            records,
            source,
            timestamp,
            total,
            cancel_event.is_set(),
        )

    def _batch_add_record(self, record, index, total):
        self._batch_records.append(record)
        iid = f"item{len(self._batch_records)}"

        if record.get("error"):
            values = (
                record["relative_path"],
                record["true_class"] or "—",
                "ОШИБКА",
                "—",
                "—",
            )
            tags = ("error",)
        else:
            values = (
                record["relative_path"],
                record["true_class"] or "—",
                record["predicted_class"],
                f"{record['confidence'] * 100:.1f} %",
                "MANUAL_REVIEW" if record["manual_review"] else "Авто",
            )
            tags = ("manual",) if record["manual_review"] else ()

        self.batch_tree.insert("", "end", iid=iid, values=values, tags=tags)
        self._batch_by_iid[iid] = record
        self.batch_progress["value"] = index
        self.batch_progress_label.configure(text=f"Обработано {index} из {total}")
        self.status_var.set(
            f"Пакетная обработка: {index}/{total} · "
            f"{self._truncate(record['relative_path'], 60)}"
        )

    def _batch_finished(self, records, source, timestamp, total, cancelled):
        self._batch_cancel = None
        self._set_batch_running(False)
        self._gallery_dirty = True

        processed = sum(1 for record in records if not record.get("error"))
        errors = len(records) - processed

        payload = {
            "source": str(source),
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "images_total": total,
            "images_processed": len(records),
            "cancelled": cancelled,
            "results": records,
        }
        json_text = json.dumps(payload, ensure_ascii=False, indent=2)
        try:
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            (RESULTS_DIR / "batch_results.json").write_text(json_text, encoding="utf-8")
            (RESULTS_DIR / f"batch_results_{timestamp}.json").write_text(
                json_text,
                encoding="utf-8",
            )
        except Exception as exc:
            self.status_var.set(f"Не удалось сохранить JSON: {exc}")

        if cancelled:
            self.batch_progress_label.configure(
                text=f"Обработано {len(records)} из {total} (остановлено)"
            )
            self.status_var.set(f"Обработка остановлена: {processed} изображений")
        else:
            self.batch_progress["value"] = total
            self.batch_progress_label.configure(text=f"Обработано {total} из {total}")
            suffix = f", ошибок: {errors}" if errors else ""
            self.status_var.set(f"Готово: обработано {processed} изображений{suffix}")

        children = self.batch_tree.get_children()
        if children:
            self.batch_tree.selection_set(children[0])
            self.batch_tree.focus(children[0])
            self.batch_tree.see(children[0])
            self._on_batch_select()

    def _batch_failed(self, message):
        self._batch_cancel = None
        self._set_batch_running(False)
        self.batch_progress_label.configure(text="Обработка не выполнена")
        self.status_var.set("Пакетная обработка не выполнена")
        messagebox.showerror("Ошибка пакетной обработки", message, parent=self.root)

    def _on_batch_select(self, _event=None):
        selection = self.batch_tree.selection()
        if not selection:
            return

        record = self._batch_by_iid.get(selection[0])
        if record is None:
            return

        self._batch_selected_record = record
        self._batch_preview_image = None

        if record.get("error"):
            self.batch_preview_title.configure(text="Ошибка обработки", fg="#a11c1c")
            self.batch_info.configure(
                text=f"{record['relative_path']}\n\n{record['error']}"
            )
            self.batch_open_btn.configure(state="disabled")
            self._render_batch_preview()
            return

        predicted = record["predicted_class"]
        self.batch_preview_title.configure(
            text=predicted,
            fg=CLASS_COLORS.get(predicted, TEXT),
        )

        result_path = Path(record["result_image"])
        try:
            with Image.open(result_path) as source_image:
                self._batch_preview_image = source_image.convert("RGB")
            review = "требуется ручной контроль" if record["manual_review"] else "автоматически"
            self.batch_info.configure(
                text=(
                    f"Файл: {record['relative_path']}\n"
                    f"Истинный класс: {record['true_class'] or '—'}\n"
                    f"Уверенность: {record['confidence'] * 100:.1f} %\n"
                    f"Контроль: {review}\n"
                    f"Сохранено: {result_path.name}"
                )
            )
            self.batch_open_btn.configure(state="normal")
        except Exception as exc:
            self.batch_info.configure(
                text=f"{record['relative_path']}\n\nНе удалось открыть результат:\n{exc}"
            )
            self.batch_open_btn.configure(state="disabled")

        self._render_batch_preview()

    def _render_batch_preview(self):
        self._draw_pil_image(
            self.batch_preview_canvas,
            self._batch_preview_image,
            "_batch_preview_photo",
            "Выберите результат в таблице",
        )

    def _open_selected_batch_image(self):
        record = self._batch_selected_record
        if record is None or record.get("error"):
            return
        path = Path(record.get("result_image") or "")
        if path.is_file():
            self._open_path(path)

    # ------------------------------------------------------ Галерея файлов --
    def _show_gallery(self):
        self.notebook.select(self.tab_gallery)

    def refresh_gallery(self, force=False):
        if not force and not self._gallery_dirty and self._gallery_items:
            return

        self._gallery_dirty = False
        self._gallery_generation += 1
        generation = self._gallery_generation

        self._gallery_selected_card = None
        self._gallery_selected_path = None
        self._gallery_preview_image = None
        self._gallery_preview_photo = None
        self._gallery_items = []
        self._gallery_photos = []
        self._gallery_metadata = self._load_gallery_metadata()

        for child in self.gallery_inner.winfo_children():
            child.destroy()
        self.gallery_open_btn.configure(state="disabled")
        self.gallery_info_label.configure(text="Выберите изображение в галерее.")
        self._render_gallery_preview()

        paths = self._scan_results()
        self._gallery_total = len(paths)
        self._gallery_shown = 0

        if self._gallery_total == 0:
            self._gallery_queue = []
            self.gallery_count_label.configure(text="Результатов пока нет")
            return

        self.gallery_count_label.configure(text=f"Загрузка 0/{self._gallery_total}…")
        self._gallery_queue = list(paths)
        self._load_gallery_chunk(generation)

    def _scan_results(self):
        if not RESULTS_DIR.is_dir():
            self._gallery_truncated = 0
            return []

        paths = [
            path
            for path in RESULTS_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        paths.sort(key=lambda path: path.stat().st_mtime, reverse=True)
        self._gallery_truncated = max(0, len(paths) - GALLERY_LIMIT)
        return paths[:GALLERY_LIMIT]

    def _load_gallery_chunk(self, generation):
        if generation != self._gallery_generation:
            return

        if not self._gallery_queue:
            text = f"{self._gallery_shown} изображений"
            if self._gallery_truncated:
                text += f" · показаны последние {self._gallery_shown}"
            self.gallery_count_label.configure(text=text)
            self._update_gallery_scrollregion()
            if self._gallery_items and self._gallery_selected_path is None:
                path, card = self._gallery_items[0]
                self._select_gallery_image(path, card)
            return

        chunk = self._gallery_queue[:6]
        del self._gallery_queue[:6]

        for path in chunk:
            if generation != self._gallery_generation:
                return

            photo = self._make_gallery_thumbnail(path)
            if photo is None:
                continue

            index = len(self._gallery_items)
            row, column = divmod(index, GALLERY_COLUMNS)
            card = self._make_gallery_card(path, photo, row, column)
            self._gallery_photos.append(photo)
            self._gallery_items.append((path, card))
            self._gallery_shown += 1

        self.gallery_count_label.configure(
            text=f"Загрузка {self._gallery_shown}/{self._gallery_total}…"
        )
        self._update_gallery_scrollregion()
        self.root.after(10, lambda: self._load_gallery_chunk(generation))

    def _make_gallery_thumbnail(self, path):
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
            image.thumbnail(GALLERY_THUMB_SIZE, Image.Resampling.LANCZOS)
            return ImageTk.PhotoImage(image)
        except Exception:
            return None

    def _make_gallery_card(self, path, photo, row, column):
        card = tk.Frame(
            self.gallery_inner,
            bg="#ffffff",
            highlightthickness=2,
            highlightbackground="#ffffff",
            cursor="hand2",
        )
        card.grid(row=row, column=column, padx=6, pady=6, sticky="n")

        image_label = tk.Label(card, image=photo, bg=PREVIEW_BG, cursor="hand2")
        image_label.pack()

        name_label = tk.Label(
            card,
            text=self._truncate(path.name, 24),
            font=("Segoe UI", 8),
            fg=TEXT,
            bg="#ffffff",
            wraplength=140,
            justify="center",
            cursor="hand2",
        )
        name_label.pack(fill="x", pady=(4, 2))

        for widget in (card, image_label, name_label):
            widget.bind(
                "<Button-1>",
                lambda _event, p=path, c=card: self._select_gallery_image(p, c),
            )
            widget.bind(
                "<Double-Button-1>",
                lambda _event, p=path: self._open_path(p),
            )
        return card

    def _select_gallery_image(self, path, card):
        if self._gallery_selected_card is not None:
            try:
                self._gallery_selected_card.configure(highlightbackground="#ffffff")
            except tk.TclError:
                pass

        card.configure(highlightbackground=ACCENT)
        self._gallery_selected_card = card
        self._gallery_selected_path = path

        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
            self._gallery_preview_image = image
            self.gallery_open_btn.configure(state="normal")

            modified = datetime.fromtimestamp(path.stat().st_mtime)
            lines = [
                path.name,
                f"{image.width}×{image.height} · {modified:%d.%m.%Y %H:%M}",
            ]

            metadata = self._gallery_metadata.get(path.name)
            if metadata and not metadata.get("error"):
                confidence = metadata.get("confidence")
                predicted = metadata.get("predicted_class") or "—"
                if confidence is not None:
                    lines.append(f"{predicted} · {confidence * 100:.1f} %")
                else:
                    lines.append(str(predicted))
                if metadata.get("manual_review"):
                    lines.append("[MANUAL_REVIEW]")

            self.gallery_info_label.configure(text="\n".join(lines))
        except Exception as exc:
            self._gallery_preview_image = None
            self.gallery_open_btn.configure(state="disabled")
            self.gallery_info_label.configure(
                text=f"{path.name}\n\nНе удалось открыть:\n{exc}"
            )

        self._render_gallery_preview()

    def _render_gallery_preview(self):
        self._draw_pil_image(
            self.gallery_preview_canvas,
            self._gallery_preview_image,
            "_gallery_preview_photo",
            "Выберите изображение в галерее",
        )

    def _load_gallery_metadata(self):
        metadata = {}
        json_path = RESULTS_DIR / "batch_results.json"
        if not json_path.is_file():
            return metadata

        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            for record in data.get("results", []):
                image_path = record.get("result_image")
                if image_path:
                    metadata[Path(image_path).name] = record
        except Exception:
            pass
        return metadata

    def _open_selected_gallery_image(self):
        path = self._gallery_selected_path
        if path is not None and path.is_file():
            self._open_path(path)

    def _on_gallery_inner_configure(self, _event=None):
        self._update_gallery_scrollregion()

    def _on_gallery_canvas_configure(self, event):
        self.gallery_canvas.itemconfigure(self.gallery_window, width=event.width)

    def _update_gallery_scrollregion(self):
        self.gallery_inner.update_idletasks()
        bbox = self.gallery_canvas.bbox("all")
        if bbox:
            self.gallery_canvas.configure(scrollregion=bbox)

    def _on_gallery_wheel(self, event):
        if getattr(event, "num", None) == 4:
            delta = -1
        elif getattr(event, "num", None) == 5:
            delta = 1
        else:
            delta = -1 if getattr(event, "delta", 0) > 0 else 1
        self.gallery_canvas.yview_scroll(delta, "units")
        return "break"

    def _draw_pil_image(self, canvas, image, photo_attr, placeholder):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 1)
        height = max(canvas.winfo_height(), 1)

        if image is None:
            canvas.create_text(
                width / 2,
                height / 2,
                text=placeholder,
                fill="#7c8494",
                font=("Segoe UI", 11),
                width=max(width - 40, 100),
                justify="center",
            )
            setattr(self, photo_attr, None)
            return

        scale = min(
            (width - 24) / image.width,
            (height - 24) / image.height,
            1.0,
        )
        size = (
            max(1, int(image.width * scale)),
            max(1, int(image.height * scale)),
        )
        resized = image.resize(size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(resized)
        setattr(self, photo_attr, photo)
        canvas.create_image(width / 2, height / 2, image=photo)

    def _open_path(self, path):
        path = Path(path)
        if not path.exists():
            messagebox.showwarning(
                "Не найдено",
                f"Путь не существует:\n{path}",
                parent=self.root,
            )
            return

        try:
            if sys.platform == "win32":
                os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Не удалось открыть", str(exc), parent=self.root)

    def _on_close(self):
        if self._batch_cancel is not None:
            self._batch_cancel.set()
        if self._dataset_cancel is not None:
            self._dataset_cancel.set()
        process = self._script_process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except Exception:
                pass
        self.root.destroy()


def main():
    _enable_high_dpi()
    root = tk.Tk()
    FreshnessApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()




