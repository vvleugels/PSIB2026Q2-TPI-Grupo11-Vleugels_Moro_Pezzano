"""Image viewer: fit, zoom (Ctrl + wheel or buttons), pan (drag) and a pixel readout hook."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Callable

from PIL import Image, ImageTk

from psib_gui.widgets import DARK


class ImageViewer(ttk.Frame):
    """Shows a PIL image. ``lookup(x, y)`` maps image pixel coordinates to a readout text."""

    def __init__(self, parent, readout: Callable[[str], None] | None = None) -> None:
        super().__init__(parent, style="Viewer.TFrame")
        self.readout = readout
        self.image: Image.Image | None = None
        self.photo: ImageTk.PhotoImage | None = None
        self.scale, self.fit = 1.0, True
        self.smooth = True
        self.message = ""
        self.lookup: Callable[[int, int], str | None] | None = None
        self.toolbar = ttk.Frame(self, style="Viewer.TFrame", padding=(10, 6))
        self.toolbar.pack(fill="x")
        self.title = tk.StringVar(value="")
        ttk.Label(self.toolbar, textvariable=self.title, style="ViewerTitle.TLabel").pack(side="left")
        for text, command in (("100%", self.zoom_100), ("Ajustar", self.zoom_fit),
                              ("+", lambda: self.zoom(1.25)), ("−", lambda: self.zoom(0.8))):
            ttk.Button(self.toolbar, text=text, style="Compact.TButton", width=len(text) + 3,
                       command=command).pack(side="right", padx=2)
        self.extra = ttk.Frame(self.toolbar, style="Viewer.TFrame")   # mode-specific controls
        self.extra.pack(side="right", padx=8)
        self.canvas = tk.Canvas(self, background=DARK, highlightthickness=0, cursor="fleur")
        self.canvas.pack(fill="both", expand=True)
        # CSV tables are shown in a real, scrollable table that replaces the canvas.
        self.table_frame = ttk.Frame(self, style="Viewer.TFrame", padding=(10, 0, 10, 10))
        self.table = ttk.Treeview(self.table_frame, show="headings")
        y_scroll = ttk.Scrollbar(self.table_frame, orient="vertical", command=self.table.yview)
        x_scroll = ttk.Scrollbar(self.table_frame, orient="horizontal", command=self.table.xview)
        self.table.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.table_frame.rowconfigure(0, weight=1)
        self.table_frame.columnconfigure(0, weight=1)
        self.table_note = tk.StringVar(value="")
        ttk.Label(self.table_frame, textvariable=self.table_note, style="ViewerTitle.TLabel").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.table_shown = False
        self.canvas.bind("<Configure>", lambda _e: self.render() if self.fit or self.image is None else None)
        self.canvas.bind("<ButtonPress-1>", lambda e: self.canvas.scan_mark(e.x, e.y))
        self.canvas.bind("<B1-Motion>", lambda e: self.canvas.scan_dragto(e.x, e.y, gain=1))
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Motion>", self._motion)
        self.canvas.bind("<Leave>", lambda _e: self.readout("") if self.readout else None)

    # -- content -------------------------------------------------------------------------
    def _use_canvas(self) -> None:
        if self.table_shown:
            self.table_frame.pack_forget()
            self.canvas.pack(fill="both", expand=True)
            self.table_shown = False

    def show_table(self, header: list[str], rows: list[list[str]], title: str = "", note: str = "") -> None:
        """Show a table (CSV) with vertical and horizontal scrollbars instead of an image."""
        from tkinter import font as tkfont
        if not self.table_shown:
            self.canvas.pack_forget()
            self.table_frame.pack(fill="both", expand=True)
            self.table_shown = True
        self.image, self.lookup, self.message = None, None, ""
        self.title.set(title)
        self.table_note.set(note)
        table = self.table
        table.delete(*table.get_children())
        columns = [f"c{index}" for index in range(len(header))]
        table.configure(columns=columns, displaycolumns=columns)
        measure = tkfont.nametofont("TkDefaultFont").measure
        for index, (column, name) in enumerate(zip(columns, header)):
            sample = [name] + [row[index] for row in rows[:200] if index < len(row)]
            width = min(max(measure(str(text)) for text in sample) + 24, 320)
            table.heading(column, text=name)
            table.column(column, width=width, minwidth=40, anchor="center", stretch=False)
        for position, row in enumerate(rows):
            table.insert("", "end", values=row, tags=("odd",) if position % 2 else ())
        table.tag_configure("odd", background="#EEF3F9")
        table.yview_moveto(0)
        table.xview_moveto(0)

    def show(self, image: Image.Image, title: str = "", *, lookup=None, smooth: bool = True,
             keep_view: bool = False) -> None:
        self._use_canvas()
        same_size = self.image is not None and self.image.size == image.size
        self.image, self.lookup, self.smooth, self.message = image, lookup, smooth, ""
        self.title.set(title)
        if not (keep_view and same_size):
            self.fit = True
        self.render()

    def show_message(self, message: str, title: str = "") -> None:
        self._use_canvas()
        self.image, self.lookup, self.message = None, None, message
        self.title.set(title)
        self.render()

    # -- drawing -------------------------------------------------------------------------
    def render(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        width, height = max(canvas.winfo_width(), 1), max(canvas.winfo_height(), 1)
        if self.image is None:
            canvas.configure(scrollregion=(0, 0, width, height))
            canvas.create_text(width / 2, height / 2, text=self.message, fill="#AAB7C8", font=("Segoe UI", 11),
                               justify="center", width=max(width - 40, 100))
            return
        image_width, image_height = self.image.size
        if self.fit:
            self.scale = min((width - 16) / image_width, (height - 16) / image_height)
            if self.smooth:
                self.scale = min(self.scale, 1.0)
        size = (max(1, round(image_width * self.scale)), max(1, round(image_height * self.scale)))
        resample = Image.Resampling.LANCZOS if self.smooth else Image.Resampling.NEAREST
        rendered = self.image if size == self.image.size else self.image.resize(size, resample)
        self.photo = ImageTk.PhotoImage(rendered)
        region = (max(size[0], width), max(size[1], height))
        canvas.configure(scrollregion=(0, 0, *region))
        canvas.create_image(region[0] / 2, region[1] / 2, image=self.photo, anchor="center")
        self._origin = ((region[0] - size[0]) / 2, (region[1] - size[1]) / 2)

    def zoom(self, factor: float) -> None:
        if self.image is None:
            return
        limit = min(16.0, (60e6 / (self.image.width * self.image.height)) ** 0.5)
        self.fit = False
        self.scale = max(0.05, min(self.scale * factor, limit))
        self.render()

    def zoom_fit(self) -> None:
        self.fit = True
        self.render()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def zoom_100(self) -> None:
        self.fit, self.scale = False, 1.0
        self.render()

    def _wheel(self, event) -> str:
        if event.state & 0x4:
            self.zoom(1.25 if event.delta > 0 else 0.8)
        else:
            self.canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
        return "break"

    def _motion(self, event) -> None:
        if self.image is None or self.lookup is None or self.readout is None:
            return
        left, top = getattr(self, "_origin", (0, 0))
        x = int((self.canvas.canvasx(event.x) - left) / max(self.scale, 1e-6))
        y = int((self.canvas.canvasy(event.y) - top) / max(self.scale, 1e-6))
        if 0 <= x < self.image.width and 0 <= y < self.image.height:
            text = self.lookup(x, y)
            if text:
                self.readout(text)


class FileList(ttk.Frame):
    """Picker for the tables and figures of a result folder; the chosen one is shown in a viewer.

    Three inputs: the type (Tabla / Figura); for a table, which one; for a figure, the case and
    the slice (figures without a case are grouped under «Generales»). ◀ ▶ move to the
    previous / next table or figure.
    """

    TABLE, FIGURE = "Tabla", "Figura"

    def __init__(self, parent, viewer: ImageViewer, note: tk.StringVar | None = None, height: int = 7) -> None:
        super().__init__(parent, style="Panel.TFrame")
        from psib_gui.results import ResultCatalog
        self.viewer, self.note = viewer, note
        self.folder = None
        self.catalog = ResultCatalog([], [])
        self.files: list[Path] = []
        self.columnconfigure(1, weight=1)
        self.kind_var, self.table_var = tk.StringVar(), tk.StringVar()
        self.group_var, self.item_var = tk.StringVar(), tk.StringVar()
        self.position = tk.StringVar(value="")

        def combo(row, text, variable, command):
            label = ttk.Label(self, text=text, style="Body.TLabel")
            box = ttk.Combobox(self, textvariable=variable, state="readonly")
            label.grid(row=row, column=0, sticky="w", padx=(0, 6), pady=2)
            box.grid(row=row, column=1, sticky="ew", pady=2)
            box.bind("<<ComboboxSelected>>", lambda _e: command())
            return label, box

        self.kind_label, self.kind_box = combo(0, "Tipo", self.kind_var, self._kind_changed)
        self.table_label, self.table_box = combo(1, "Tabla", self.table_var, self._show_current)
        self.group_label, self.group_box = combo(1, "Caso", self.group_var, self._group_changed)
        self.item_label, self.item_box = combo(2, "Corte", self.item_var, self._show_current)
        nav = ttk.Frame(self, style="Panel.TFrame")
        nav.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.prev_button = ttk.Button(nav, text="◀", width=4, style="Compact.TButton", command=lambda: self.step(-1))
        self.next_button = ttk.Button(nav, text="▶", width=4, style="Compact.TButton", command=lambda: self.step(1))
        self.prev_button.pack(side="left")
        self.next_button.pack(side="right")
        ttk.Label(nav, textvariable=self.position, style="Body.TLabel", anchor="center").pack(
            side="left", fill="x", expand=True)
        self._layout()

    # -- loading -------------------------------------------------------------------------
    def load(self, folder, select_first: bool = True) -> int:
        from psib_gui.results import result_catalog
        self.folder = folder
        self.catalog = result_catalog(folder)
        self.files = [path for _, path in self.catalog.tables] + [entry.path for entry in self.catalog.figures]
        kinds = ([self.TABLE] if self.catalog.tables else []) + ([self.FIGURE] if self.catalog.figures else [])
        self.kind_box.configure(values=kinds)
        self.table_box.configure(values=[label for label, _ in self.catalog.tables])
        self.group_box.configure(values=self.catalog.groups())
        self.table_var.set(self.catalog.tables[0][0] if self.catalog.tables else "")
        if self.catalog.figures:
            self._select_figure(self.catalog.figures[0])
        else:
            self.group_var.set("")
            self.item_var.set("")
        self.kind_var.set(self.FIGURE if self.catalog.figures else (self.TABLE if self.catalog.tables else ""))
        self._layout()
        if not kinds:
            self.position.set("Sin tablas ni figuras")
        elif select_first:
            self._show_current()
        else:
            self._update_position()
        return len(self.files)

    # -- selection -----------------------------------------------------------------------
    def _layout(self) -> None:
        figure = self.kind_var.get() == self.FIGURE
        for widget in (self.table_label, self.table_box):
            widget.grid_remove() if figure else widget.grid()
        for widget in (self.group_label, self.group_box, self.item_label, self.item_box):
            widget.grid() if figure else widget.grid_remove()

    def _kind_changed(self) -> None:
        self._layout()
        self._show_current()

    def _group_changed(self) -> None:
        items = self.catalog.items(self.group_var.get())
        self._fill_items(self.group_var.get())
        self.item_var.set(items[0].item if items else "")
        self._show_current()

    def _fill_items(self, group: str) -> None:
        items = self.catalog.items(group)
        self.item_box.configure(values=[entry.item for entry in items])
        sliced = bool(items) and all(entry.item.startswith("corte") for entry in items)
        self.item_label.configure(text="Corte" if sliced else "Figura")

    def _select_figure(self, entry) -> None:
        self.group_var.set(entry.group)
        self._fill_items(entry.group)
        self.item_var.set(entry.item)

    def _figure_index(self) -> int:
        for index, entry in enumerate(self.catalog.figures):
            if entry.group == self.group_var.get() and entry.item == self.item_var.get():
                return index
        return -1

    def _table_index(self) -> int:
        labels = [label for label, _ in self.catalog.tables]
        return labels.index(self.table_var.get()) if self.table_var.get() in labels else -1

    def current_path(self) -> Path | None:
        if self.kind_var.get() == self.FIGURE:
            index = self._figure_index()
            return self.catalog.figures[index].path if index >= 0 else None
        index = self._table_index()
        return self.catalog.tables[index][1] if index >= 0 else None

    def step(self, direction: int) -> None:
        if self.kind_var.get() == self.FIGURE:
            index, total = self._figure_index(), len(self.catalog.figures)
            if total and 0 <= index + direction < total:
                self._select_figure(self.catalog.figures[index + direction])
                self._show_current()
        else:
            index, total = self._table_index(), len(self.catalog.tables)
            if total and 0 <= index + direction < total:
                self.table_var.set(self.catalog.tables[index + direction][0])
                self._show_current()

    def _update_position(self) -> None:
        if self.kind_var.get() == self.FIGURE:
            index, total, noun = self._figure_index(), len(self.catalog.figures), "Figura"
        else:
            index, total, noun = self._table_index(), len(self.catalog.tables), "Tabla"
        self.position.set(f"{noun} {index + 1} de {total}" if total and index >= 0 else "")
        self.prev_button.state(["!disabled"] if index > 0 else ["disabled"])
        self.next_button.state(["!disabled"] if 0 <= index < total - 1 else ["disabled"])

    def _show_current(self) -> None:
        from psib_gui.results import figure_note, read_table
        self._update_position()
        path = self.current_path()
        if path is None:
            return
        try:
            if self.kind_var.get() == self.FIGURE:
                with Image.open(path) as source:
                    image = source.convert("RGB")
                self.viewer.show(image, path.stem.replace("_", " "))
                text = figure_note(path)
            else:
                header, rows, total = read_table(path)
                shown = f"{len(rows)} de {total} filas" if total > len(rows) else f"{total} filas"
                self.viewer.show_table(header, rows, self.table_var.get(), f"{path.name} · {shown}")
                text = f"Tabla «{self.table_var.get()}» (archivo {path.name}): {shown}, {len(header)} columnas."
        except (OSError, ValueError) as exc:
            self.viewer.show_message(f"No se pudo abrir {path.name}: {exc}")
            return
        if self.note is not None:
            self.note.set(text)
