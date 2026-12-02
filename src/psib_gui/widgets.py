"""Reusable Tk widgets and the visual style of the GUI."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Any, Callable

from psib_gui.forms import Field

BG = "#F3F6FB"
CARD = "#FFFFFF"
INK = "#20334F"
MUTED = "#68778D"
ACCENT = "#F5A524"
DARK = "#111C2E"


def configure_styles(root: tk.Tk) -> None:
    style = ttk.Style(root)
    style.theme_use("clam")
    font = ("Segoe UI", 9)
    style.configure(".", font=font)
    style.configure("Panel.TFrame", background=BG)
    style.configure("Card.TFrame", background=CARD, relief="solid", borderwidth=1, bordercolor="#DCE4EE")
    style.configure("Header.TFrame", background="#172B4D")
    style.configure("Header.TLabel", background="#172B4D", foreground="#FFFFFF", font=("Segoe UI", 12, "bold"))
    style.configure("HeaderSub.TLabel", background="#172B4D", foreground="#A9C7F0", font=("Segoe UI", 9))
    style.configure("Mode.TButton", background="#24446F", foreground="#DAE8FC", font=("Segoe UI", 9, "bold"),
                    padding=(14, 6), borderwidth=0)
    style.map("Mode.TButton", background=[("selected", ACCENT), ("active", "#2E5487")],
              foreground=[("selected", "#17262B")])
    style.configure("Viewer.TFrame", background=DARK)
    style.configure("Viewer.TLabel", background=DARK, foreground="#D7E0ED", font=("Segoe UI", 9))
    style.configure("ViewerTitle.TLabel", background=DARK, foreground="#D7E0ED", font=("Segoe UI", 10, "bold"))
    style.configure("Title.TLabel", background=BG, foreground="#1D2F49", font=("Segoe UI", 12, "bold"))
    style.configure("Sub.TLabel", background=BG, foreground=INK, font=("Segoe UI", 9, "bold"))
    style.configure("Body.TLabel", background=BG, foreground=MUTED, font=font)
    style.configure("CardTitle.TLabel", background=CARD, foreground=INK, font=("Segoe UI", 11, "bold"))
    style.configure("CardBody.TLabel", background=CARD, foreground="#3B4C63", font=font)
    style.configure("BigTitle.TLabel", background=BG, foreground="#1D2F49", font=("Segoe UI", 20, "bold"))
    style.configure("Warning.TLabel", background="#FFF4DE", foreground="#7A4B00", font=font, padding=(8, 6))
    style.configure("Good.TLabel", background="#E8F4ED", foreground="#28734B", font=font, padding=(8, 6))
    style.configure("TCheckbutton", background=BG, foreground=INK)
    style.configure("Card.TCheckbutton", background=CARD)
    style.configure("Primary.TButton", background=ACCENT, foreground="#17262B", font=("Segoe UI", 10, "bold"),
                    padding=(12, 8), borderwidth=0)
    style.map("Primary.TButton", background=[("disabled", "#E8D9B8"), ("pressed", "#DD9013"), ("active", "#DD9013")])
    for name, pad in (("Secondary.TButton", (12, 7)), ("Compact.TButton", (4, 6))):
        style.configure(name, background=CARD, foreground="#29405F", font=("Segoe UI", 9, "bold"),
                        padding=pad, borderwidth=1, bordercolor="#D7E0EC")
        style.map(name, background=[("disabled", "#F4F6F9"), ("pressed", "#E6EDF6"), ("active", "#F5F8FC")],
                  foreground=[("disabled", "#A9B4C3")])
    style.configure("Step.TButton", background=BG, foreground="#53647B", anchor="w", padding=(10, 7),
                    borderwidth=0, font=("Segoe UI", 9))
    style.map("Step.TButton", background=[("selected", ACCENT), ("active", "#E6ECF4")],
              foreground=[("selected", "#17262B"), ("active", INK)])
    style.configure("Fold.TButton", background="#E9EFF7", foreground=INK, anchor="w",
                    font=("Segoe UI", 9, "bold"), padding=(8, 6), borderwidth=0)
    style.map("Fold.TButton", background=[("active", "#DCE5F1")])
    style.configure("StatusBar.TFrame", background="#E6ECF4")
    style.configure("StatusBar.TLabel", background="#E6ECF4", foreground="#53647B")
    for state, bg, fg in (("Ready", "#E8F4ED", "#28734B"), ("Running", "#EAF1FC", "#2859A2"),
                          ("Success", "#E8F4ED", "#28734B"), ("Error", "#FCEBEC", "#A83B43")):
        style.configure(f"Status{state}.TFrame", background=bg)
        style.configure(f"Status{state}.TLabel", background=bg, foreground=fg, font=("Segoe UI", 9, "bold"))
    style.configure("Run.Horizontal.TProgressbar", background="#3475D7", troughcolor="#DFE8F5")
    style.configure("Treeview", rowheight=22)
    style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))


def add_tooltip(widget: tk.Widget, text: str) -> None:
    def show(_event):
        tip = tk.Toplevel(widget)
        tip.wm_overrideredirect(True)
        tip.wm_geometry(f"+{widget.winfo_rootx()}+{widget.winfo_rooty() + widget.winfo_height() + 2}")
        tk.Label(tip, text=text, background=INK, foreground="#FFFFFF", font=("Segoe UI", 8),
                 padx=6, pady=2, wraplength=320, justify="left").pack()
        widget._tooltip = tip  # type: ignore[attr-defined]

    def hide(_event):
        tip = getattr(widget, "_tooltip", None)
        if tip is not None:
            tip.destroy()
            widget._tooltip = None  # type: ignore[attr-defined]
    widget.bind("<Enter>", show, add="+")
    widget.bind("<Leave>", hide, add="+")


def wrap_label(parent, text: str = "", style: str = "Body.TLabel", textvariable=None, **pack) -> ttk.Label:
    """Label that re-wraps to its real width (never overflows a narrow sidebar)."""
    label = ttk.Label(parent, text=text, style=style, textvariable=textvariable, justify="left", wraplength=260)
    label.pack(fill="x", **({"pady": (0, 4)} | pack))
    label.bind("<Configure>", lambda event: label.configure(wraplength=max(event.width - 4, 80)), add="+")
    return label


class ScrollableFrame(ttk.Frame):
    """Vertical scroll container; children go into ``.body``."""

    def __init__(self, parent, padding=(10, 6, 10, 12)) -> None:
        super().__init__(parent, style="Panel.TFrame")
        self.canvas = tk.Canvas(self, background=BG, highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.body = ttk.Frame(self.canvas, style="Panel.TFrame", padding=padding)
        item = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(item, width=e.width))
        self.body.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

    def contains(self, widget) -> bool:
        return widget is not None and str(widget).startswith(str(self))

    def scroll(self, delta: int) -> None:
        if self.body.winfo_height() > self.canvas.winfo_height():
            self.canvas.yview_scroll(-1 if delta > 0 else 1, "units")

    def to_top(self) -> None:
        self.canvas.yview_moveto(0)


class CollapsibleSection:
    def __init__(self, parent, title: str, expanded: bool = False) -> None:
        self.title = title
        self.frame = ttk.Frame(parent, style="Panel.TFrame")
        self.frame.pack(fill="x", pady=2)
        self.header = ttk.Button(self.frame, style="Fold.TButton", command=self.toggle)
        self.header.pack(fill="x")
        self.body = ttk.Frame(self.frame, style="Panel.TFrame", padding=(8, 4, 0, 6))
        self.expanded = False
        self.expand() if expanded else self._label()

    def _label(self) -> None:
        self.header.configure(text=f"{'▾' if self.expanded else '▸'}  {self.title}")

    def expand(self) -> None:
        if not self.expanded:
            self.body.pack(fill="x")
            self.expanded = True
            self._label()

    def collapse(self) -> None:
        if self.expanded:
            self.body.pack_forget()
            self.expanded = False
            self._label()

    def toggle(self) -> None:
        self.collapse() if self.expanded else self.expand()


def sortable_table(parent, columns, height: int = 6) -> ttk.Treeview:
    """Treeview (key, title, width) whose headings sort numerically; rows tagged "mean" stay last."""
    holder = ttk.Frame(parent, style="Panel.TFrame")
    holder.pack(fill="both", expand=True, pady=(2, 4))
    table = ttk.Treeview(holder, columns=[key for key, _, _ in columns], show="headings", height=height)
    for key, title, width in columns:
        table.heading(key, text=title, command=lambda column=key: sort_table(table, column))
        table.column(key, width=width, anchor="center", stretch=True)
    table.tag_configure("mean", background="#DDE7F3", font=("Segoe UI", 9, "bold"))
    scroll = ttk.Scrollbar(holder, orient="vertical", command=table.yview)
    table.configure(yscrollcommand=scroll.set)
    table.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")
    return table


def sort_table(table: ttk.Treeview, column: str) -> None:
    descending = getattr(table, "_sorted", None) == (column, False)

    def key(item):
        text = str(table.set(item, column)).split("/")[0].strip()
        try:
            return (0, float(text))
        except ValueError:
            return (1, text)
    children = table.get_children("")
    fixed = [item for item in children if "mean" in table.item(item, "tags")]
    items = sorted((item for item in children if item not in fixed), key=key, reverse=descending)
    for position, item in enumerate(items + fixed):
        table.move(item, "", position)
    table._sorted = (column, descending)  # type: ignore[attr-defined]


def fill_table(table: ttk.Treeview, rows, mean_last: bool = False) -> None:
    table.delete(*table.get_children())
    for index, values in enumerate(rows):
        tags = ("mean",) if mean_last and index == len(rows) - 1 else ()
        table.insert("", "end", values=values, tags=tags)


class LogView(ttk.Frame):
    def __init__(self, parent, height: int = 12) -> None:
        super().__init__(parent, style="Panel.TFrame")
        self.text = tk.Text(self, wrap="word", height=height, state="disabled", font=("Cascadia Mono", 8),
                            background=DARK, foreground="#D7E0ED", relief="flat", padx=8, pady=6)
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        for tag, color in (("success", "#71D6A0"), ("error", "#FF8D95"), ("accent", "#83B8FF")):
            self.text.tag_configure(tag, foreground=color)

    def append(self, line: str, tag: str | None = None) -> None:
        lowered = line.lower()
        if tag is None:
            if "error" in lowered or "traceback" in lowered:
                tag = "error"
            elif line.startswith(">"):
                tag = "accent"
            elif "completed" in lowered or "listo" in lowered:
                tag = "success"
        self.text.configure(state="normal")
        self.text.insert("end", line + "\n", (tag,) if tag else ())
        self.text.see("end")
        self.text.configure(state="disabled")


class FieldForm:
    """Tk widgets for a list of :class:`Field`; hides fields whose ``when`` is false.

    ``on_change(values)`` runs after every edit (debounced by ``delay_ms``).
    """

    def __init__(self, parent, fields: list[Field], values: dict[str, Any],
                 on_change: Callable[[dict[str, Any]], None] | None = None, delay_ms: int = 350) -> None:
        self.frame = ttk.Frame(parent, style="Panel.TFrame")
        self.frame.pack(fill="x")
        self.frame.columnconfigure(0, weight=1)
        self.fields, self.on_change, self.delay_ms = fields, on_change, delay_ms
        self.vars: dict[str, tk.Variable] = {}
        self.rows: dict[str, ttk.Frame] = {}
        self._after = None
        self._loading = False
        for index, item in enumerate(fields):
            row = ttk.Frame(self.frame, style="Panel.TFrame")
            row.grid(row=index, column=0, sticky="ew", pady=1)
            row.columnconfigure(0, weight=1)
            if item.kind == "bool":
                var = tk.BooleanVar(value=bool(values.get(item.key, item.default)))
                ttk.Checkbutton(row, text=item.label, variable=var).grid(row=0, column=0, columnspan=2, sticky="w")
            else:
                var = tk.StringVar(value=str(values.get(item.key, item.default)))
                ttk.Label(row, text=item.label, style="Body.TLabel").grid(row=0, column=0, sticky="w")
                if item.kind == "choice":
                    widget = ttk.Combobox(row, textvariable=var, values=item.choices, state="readonly", width=20)
                else:
                    widget = ttk.Entry(row, textvariable=var, width=10)
                widget.grid(row=0, column=1, sticky="e", padx=(6, 0))
            if item.hint:
                hint = ttk.Label(row, text=item.hint, style="Body.TLabel", wraplength=250, justify="left",
                                 font=("Segoe UI", 8))
                hint.grid(row=1, column=0, columnspan=2, sticky="w")
            var.trace_add("write", lambda *_a: self._changed())
            self.vars[item.key], self.rows[item.key] = var, row
        self.refresh_visibility()

    def values(self) -> dict[str, Any]:
        return {key: var.get() for key, var in self.vars.items()}

    def set_values(self, values: dict[str, Any]) -> None:
        self._loading = True
        try:
            for key, var in self.vars.items():
                if key in values:
                    var.set(values[key])
        finally:
            self._loading = False
        self.refresh_visibility()

    def refresh_visibility(self) -> None:
        values = self.values()
        for item in self.fields:
            row = self.rows[item.key]
            row.grid() if item.visible(values) else row.grid_remove()

    def _changed(self) -> None:
        self.refresh_visibility()
        if self._loading or self.on_change is None:
            return
        if self._after is not None:
            self.frame.after_cancel(self._after)
        self._after = self.frame.after(self.delay_ms, self._fire)

    def _fire(self) -> None:
        self._after = None
        self.on_change(self.values())
