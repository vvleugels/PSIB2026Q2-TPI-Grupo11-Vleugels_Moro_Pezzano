"""«Laboratorio de imágenes»: step-by-step view of one slice, with every filter and detector.

Top: strip of stages (original → window → smoothing → enhancement → edges → threshold →
morphology → result). Click a stage to enlarge it and edit only its parameters on the left.
"Fijar como A" keeps the current variant so a second one (B) can be compared side by side.
Nothing here changes the final flow: "Guardar como configuración…" writes a new YAML that the
final flow uses only if it is chosen in its Método step.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
import copy
from datetime import datetime
import os
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk
import yaml

from psib.core.config import load_config
from psib.core.data_io import list_cases, load_case
from psib.explore.stages import STAGE_TITLES, StageEngine
from psib_gui import forms, render, results
from psib_gui.tasks import Task, console_python
from psib_gui.viewer import ImageViewer
from psib_gui.widgets import (BG, DARK, CollapsibleSection, FieldForm, LogView, ScrollableFrame, add_tooltip, heading,
                              wrap_label)

THUMB = 112
LAB_RUN_CONFIG = forms.PROFILE_DIR / "lab-run.yaml"
CLASSIFIER_OPTIONS = {"Otsu": "otsu", "Otsu + regresión logística con GLCM": "glcm",
                      "Otsu + regresión logística con GLCM y wavelets": "glcm_wavelets"}


class LabMode(ttk.Frame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent, style="Panel.TFrame")
        self.app = app
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lab")
        self.token = 0
        self.volume = self.labels = self.spacing = None
        self.case_id: int | None = None
        self.engines: OrderedDict[tuple, StageEngine] = OrderedDict()
        self.pinned_engines: OrderedDict[tuple, StageEngine] = OrderedDict()
        self.stages = None
        self.pinned: dict | None = None
        self.stages_a = None
        self.selected = "result"
        self.thumb_photos: list[ImageTk.PhotoImage] = []
        self._slice_after = None
        self.cfg = load_config(forms.LAB_CONFIG)
        self.source = "config/explore/lab.yaml"

        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        left = ttk.Frame(self, style="Panel.TFrame", width=380)
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_propagate(False)
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.panel = ScrollableFrame(left)
        self.panel.grid(row=0, column=0, sticky="nsew")
        right = ttk.Frame(self, style="Viewer.TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(2, weight=1)
        right.columnconfigure(0, weight=1)
        self.strip = tk.Canvas(right, height=THUMB + 46, background="#0C1524", highlightthickness=0)
        self.strip.grid(row=0, column=0, sticky="ew")
        self.strip_scroll = ttk.Scrollbar(right, orient="horizontal", command=self.strip.xview)
        self.strip.configure(xscrollcommand=self.strip_scroll.set)
        self.strip.bind("<Button-1>", self.on_strip_click)
        self.strip.bind("<Configure>", lambda _e: self.after_idle(self.redraw_strip_only))
        self.viewer = ImageViewer(right, readout=app.readout)
        self.viewer.grid(row=2, column=0, sticky="nsew")
        self.viewer.show_message("Laboratorio de imágenes.\n\nElegí un caso a la izquierda: arriba aparece la tira de "
                                 "etapas del corte. Hacé clic en una etapa para agrandarla y cambiar solo sus "
                                 "parámetros.")
        self.build_panel(self.panel.body)
        self.refresh_cases()

    # ----------------------------------------------------------------------------------
    # Left panel
    # ----------------------------------------------------------------------------------
    def build_panel(self, parent) -> None:
        ttk.Label(parent, text="Caso y corte", style="Title.TLabel").pack(anchor="w")
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=2)
        self.case_var = tk.StringVar()
        self.case_combo = ttk.Combobox(row, textvariable=self.case_var, state="readonly", width=8)
        self.case_combo.pack(side="left")
        self.case_combo.bind("<<ComboboxSelected>>", lambda _e: self.load_selected_case())
        self.case_info = tk.StringVar(value="Elegí un caso.")
        wrap_label(parent, textvariable=self.case_info)
        slice_row = ttk.Frame(parent, style="Panel.TFrame")
        slice_row.pack(fill="x")
        self.slice_var = tk.IntVar(value=0)
        self.slice_scale = ttk.Scale(slice_row, from_=0, to=0, command=self.on_slice_scale)
        self.slice_scale.pack(side="left", fill="x", expand=True)
        self.slice_spin = ttk.Spinbox(slice_row, from_=0, to=0, width=5, textvariable=self.slice_var,
                                      command=self.on_slice_spin)
        self.slice_spin.pack(side="left", padx=(6, 0))
        self.slice_spin.bind("<Return>", lambda _e: self.on_slice_spin())
        jumps = ttk.Frame(parent, style="Panel.TFrame")
        jumps.pack(fill="x", pady=(3, 6))
        largest = ttk.Button(jumps, text="Mayor tumor", style="Compact.TButton", command=self.jump_largest)
        largest.pack(side="left", fill="x", expand=True)
        selected = ttk.Button(jumps, text="Corte de la selección ▶", style="Compact.TButton",
                              command=self.jump_selected)
        selected.pack(side="left", fill="x", expand=True, padx=(4, 0))
        add_tooltip(largest, "Corte con más tumor de referencia")
        add_tooltip(selected, "Siguiente corte de la selección 2D actual (results/selected_cases_slices.csv)")

        ttk.Separator(parent).pack(fill="x", pady=4)
        self.stage_title = tk.StringVar(value="Etapa")
        self.stage_help = tk.StringVar()
        heading(parent, textvariable=self.stage_title, info=self.stage_help, pady=(0, 4))
        self.form_host = ttk.Frame(parent, style="Panel.TFrame")
        self.form_host.pack(fill="x")
        self.stage_info = tk.StringVar()
        info = ttk.Label(parent, textvariable=self.stage_info, style="Good.TLabel", justify="left", wraplength=300)
        info.pack(fill="x", pady=(6, 4))
        info.bind("<Configure>", lambda e: info.configure(wraplength=max(e.width - 16, 80)), add="+")
        self.error_text = tk.StringVar()
        self.error_label = ttk.Label(parent, textvariable=self.error_text, style="Warning.TLabel", wraplength=300)

        classifier = CollapsibleSection(parent, "Método de clasificación", expanded=True,
            info="Otsu propone regiones. Los clasificadores conservan o descartan componentes usando modelos entrenados por paciente.")
        self.classification_var = tk.StringVar(value="Otsu")
        self.model_folder = None
        self.classification_combo = ttk.Combobox(classifier.body, textvariable=self.classification_var,
            values=tuple(CLASSIFIER_OPTIONS), state="readonly")
        self.classification_combo.pack(fill="x", pady=2)
        self.classification_combo.bind("<<ComboboxSelected>>", lambda _e: self.change_classifier())
        self.comparison_speed = tk.StringVar(value="Rápida (hasta 8 cortes por caso)")
        ttk.Combobox(classifier.body, textvariable=self.comparison_speed, state="readonly",
                     values=("Rápida (hasta 8 cortes por caso)", "Completa (más cortes)")).pack(fill="x", pady=2)
        ttk.Button(classifier.body, text="Comparar Dice y entrenar modelos", style="Primary.TButton",
                   command=self.compare_wavelets).pack(fill="x", pady=3)
        ttk.Button(classifier.body, text="Elegir carpeta de comparación…", style="Compact.TButton",
                   command=self.choose_model_folder).pack(fill="x", pady=2)
        self.model_info = tk.StringVar(value="Elegí una comparación para usar un clasificador.")
        wrap_label(classifier.body, textvariable=self.model_info)
        self.sync_classifier()

        source = CollapsibleSection(parent, "Configuración de partida y presets", expanded=True,
                                    info="Partí de un preset o de un YAML. «Guardar como configuración…» guarda un "
                                         "YAML nuevo con lo probado; el flujo final no cambia hasta que elijas ese "
                                         "archivo en su paso «Método».")
        self.source_text = tk.StringVar()
        wrap_label(source.body, textvariable=self.source_text)
        prow = ttk.Frame(source.body, style="Panel.TFrame")
        prow.pack(fill="x", pady=2)
        self.preset_var = tk.StringVar(value=forms.FINAL_PRESET)
        ttk.Combobox(prow, textvariable=self.preset_var, values=forms.list_presets(), state="readonly").pack(
            side="left", fill="x", expand=True)
        ttk.Button(prow, text="Aplicar", style="Compact.TButton", command=self.apply_preset).pack(side="left", padx=(4, 0))
        buttons = ttk.Frame(source.body, style="Panel.TFrame")
        buttons.pack(fill="x", pady=2)
        ttk.Button(buttons, text="Cargar YAML…", style="Compact.TButton", command=self.choose_file).pack(
            side="left", fill="x", expand=True)
        ttk.Button(buttons, text="Restaurar lab.yaml", style="Compact.TButton",
                   command=lambda: self.load_file(forms.LAB_CONFIG)).pack(side="left", fill="x", expand=True, padx=(4, 0))
        ttk.Button(source.body, text="Guardar como configuración…", style="Primary.TButton",
                   command=self.save_config).pack(fill="x", pady=(6, 2))

        compare = CollapsibleSection(parent, "Comparar A/B",
                                     info="Fijá la variante actual como A, cambiá parámetros (B) y mirá las dos "
                                          "tiras: la etapa elegida se muestra lado a lado (A a la izquierda).")
        crow = ttk.Frame(compare.body, style="Panel.TFrame")
        crow.pack(fill="x", pady=2)
        ttk.Button(crow, text="Fijar la actual como A", style="Compact.TButton", command=self.pin).pack(
            side="left", fill="x", expand=True)
        ttk.Button(crow, text="Quitar A", style="Compact.TButton", command=self.unpin).pack(
            side="left", fill="x", expand=True, padx=(4, 0))
        self.diff_text = tk.StringVar(value="Sin variante A.")
        wrap_label(compare.body, textvariable=self.diff_text)

        view = CollapsibleSection(parent, "Visualización")
        self.show_reference = tk.BooleanVar(value=True)
        self.show_prediction = tk.BooleanVar(value=True)
        self.show_liver = tk.BooleanVar(value=False)
        self.crop = tk.BooleanVar(value=True)
        for text, var in (("Referencia (contorno celeste)", self.show_reference),
                          ("Máscaras (rojo: cruda · naranja: final)", self.show_prediction),
                          ("Contorno del hígado", self.show_liver), ("Recortar al hígado", self.crop)):
            ttk.Checkbutton(view.body, text=text, variable=var, command=self.redraw).pack(anchor="w")
        ttk.Label(view.body, text="Opacidad de las máscaras", style="Body.TLabel").pack(anchor="w", pady=(4, 0))
        self.opacity = tk.DoubleVar(value=0.45)
        ttk.Scale(view.body, from_=0.1, to=1.0, variable=self.opacity, command=lambda _v: self.redraw()).pack(fill="x")

        tools = CollapsibleSection(parent, "Herramientas (scripts del laboratorio)",
                                   info="Cada herramienta corre un script de scripts/explore con los parámetros "
                                        "actuales (se guardan en .psib_gui/lab-run.yaml). La salida aparece en el "
                                        "registro. Pasá el mouse sobre cada botón para ver qué hace.")
        for spec in forms.TOOLS:
            button = ttk.Button(tools.body, text=spec.title, style="Secondary.TButton",
                                command=lambda s=spec: ToolDialog(self, s))
            button.pack(fill="x", pady=1)
            add_tooltip(button, spec.description)
        self.last_output: Path | None = None
        ttk.Button(tools.body, text="Abrir la última carpeta de resultados", style="Compact.TButton",
                   command=self.open_last_output).pack(fill="x", pady=(6, 0))

        log = CollapsibleSection(parent, "Registro")
        self.log = LogView(log.body, height=10)
        self.log.pack(fill="both", expand=True)
        self.update_source_text()
        self.show_stage_panel("result")

    def wheel(self, event) -> bool:
        if self.panel.contains(self.winfo_containing(event.x_root, event.y_root)):
            self.panel.scroll(event.delta)
            return True
        return False

    # ----------------------------------------------------------------------------------
    # Configuration
    # ----------------------------------------------------------------------------------
    def update_source_text(self) -> None:
        detector = self.cfg.get("detection", {})
        method = f"detector {detector.get('method')}" if detector.get("enabled") else \
            f"umbral {self.cfg.get('segmentation', {}).get('method')}"
        self.source_text.set(f"Partiendo de: {self.source} · {method}")

    def set_config(self, cfg: dict, source: str | None = None) -> None:
        self.cfg = cfg
        self.sync_classifier()
        if source:
            self.source = source
        self.update_source_text()
        self.show_stage_panel(self.selected)
        self.request_compute()

    def sync_classifier(self) -> None:
        if not hasattr(self, "classification_var"):
            return
        selected = self.cfg.get("classification", {})
        method = selected.get("method", "otsu")
        self.classification_var.set(next((label for label, value in CLASSIFIER_OPTIONS.items() if value == method), "Otsu"))
        path = selected.get("model_path")
        if path and Path(path).name == f"{method}.json":   # a comparison folder holds one file per method
            self.model_folder = Path(path).parent
        self.model_info.set(str(path) if path else str(self.model_folder) if self.model_folder else
                            "Elegí una comparación para usar un clasificador.")

    def change_classifier(self) -> None:
        method = CLASSIFIER_OPTIONS[self.classification_var.get()]
        self.cfg["classification"] = {"method": method}
        if method != "otsu" and self.model_folder:
            self.cfg["classification"]["model_path"] = str(self.model_folder / f"{method}.json")
        self.update_diff()
        if method == "otsu" or self.model_folder:
            self.request_compute()

    def choose_model_folder(self) -> None:
        from tkinter import filedialog
        folder = filedialog.askdirectory(title="Carpeta con glcm.json y glcm_wavelets.json",
                                         initialdir=str(Path(self.cfg["_output_dir"]) / "wavelet_comparison"))
        if folder:
            path = Path(folder)
            if not all((path / f"{m}.json").is_file() for m in ("glcm", "glcm_wavelets")):
                messagebox.showerror("Carpeta inválida", "La carpeta debe contener glcm.json y glcm_wavelets.json.")
                return
            self.model_folder = path
            self.model_info.set(str(path))
            self.change_classifier()

    def compare_wavelets(self) -> None:
        cfg = self.write_run_config()
        output = Path(self.cfg["_output_dir"]) / "wavelet_comparison" / datetime.now().strftime("%Y%m%d-%H%M%S")
        script_path = forms.ROOT / "scripts" / "explore" / "compare_wavelets.py"
        def finished(code):
            if code == 0:
                self.model_folder = output
                self.model_info.set(str(output))
                self.change_classifier()
                import pandas as pd
                summary = pd.read_csv(output / "summary.csv").set_index("method")
                messagebox.showinfo("Comparación terminada", "Dice medio por paciente\n" +
                    "\n".join(f"{label}: {summary.loc[m, 'mean']:.3f}" for label, m in
                              (("Otsu", "otsu"), ("GLCM", "glcm"), ("GLCM + wavelets", "glcm_wavelets"))) +
                    f"\n\nTablas y modelos en {output}")
        args = [console_python(), str(script_path), "--config", str(cfg), "--output", str(output)]
        if self.comparison_speed.get().startswith("Rápida"):
            args.append("--quick")
        self.app.start_task(Task("wavelets", "Comparando Otsu, GLCM y wavelets…", args,
            owner="lab", on_done=finished))

    def apply_preset(self) -> None:
        try:
            cfg = forms.apply_preset(self.cfg, self.preset_var.get())
            forms.form_to_config(cfg, forms.config_to_form(cfg))   # validates the form values
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("Preset inválido", str(exc))
            return
        self.log.append(f"Preset aplicado: {self.preset_var.get()}")
        self.set_config(cfg, f"{self.source} + preset «{self.preset_var.get()}»")

    def choose_file(self) -> None:
        selected = filedialog.askopenfilename(title="Configuración o preset", initialdir=str(forms.PRESETS_DIR.parent),
                                              filetypes=(("YAML", "*.yaml *.yml"), ("Todos", "*.*")))
        if selected:
            self.load_file(Path(selected))

    def load_file(self, path: Path) -> None:
        """A full config (with extends/data_dir) replaces the current one; a preset is overlaid."""
        try:
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
            if "extends" in raw or "data_dir" in raw:
                cfg = load_config(path)
            else:
                cfg = forms.deep_merge(self.cfg, {k: v for k, v in raw.items() if k != "detection"})
                if "detection" in raw:
                    cfg["detection"] = copy.deepcopy(raw["detection"])
        except Exception as exc:  # noqa: BLE001 - shown to the user
            messagebox.showerror("No se pudo cargar", f"{path}\n\n{exc}")
            return
        try:
            shown = str(Path(path).resolve().relative_to(forms.ROOT))
        except ValueError:
            shown = str(path)
        self.log.append(f"Configuración cargada: {shown}")
        data_changed = cfg.get("data_dir") != self.cfg.get("data_dir")
        self.set_config(cfg, shown)
        if data_changed:
            self.refresh_cases()

    def save_config(self) -> None:
        classification = self.cfg.get("classification", {})
        if classification.get("method", "otsu") != "otsu" and not classification.get("model_path"):
            messagebox.showerror("Falta el modelo", "Ejecutá la comparación o elegí su carpeta antes de guardar.")
            return
        if classification.get("method", "otsu") != "otsu" and self.cfg.get("detection", {}).get("enabled"):
            messagebox.showerror("Métodos incompatibles", "Elegí Otsu sin detector experimental para guardar el clasificador.")
            return
        path = filedialog.asksaveasfilename(title="Guardar configuración", initialdir=str(forms.LAB_CONFIG.parent),
                                            initialfile=f"lab_{datetime.now():%Y%m%d-%H%M}.yaml",
                                            defaultextension=".yaml", filetypes=(("YAML", "*.yaml"),))
        if not path:
            return
        try:
            saved = forms.save_lab_config(self.cfg, Path(path))
        except OSError as exc:   # e.g. the trained model was deleted
            messagebox.showerror("No se pudo guardar", str(exc))
            return
        self.log.append(f"Configuración guardada en {saved}")
        note = ("\n\nAtención: usa un detector experimental, así que el flujo final no la va a aceptar; "
                "sirve para las herramientas del laboratorio." if self.cfg.get("detection", {}).get("enabled") else
                "\n\nPara usarla en el flujo final: Flujo final → Método → «Usar otra configuración…».")
        messagebox.showinfo("Configuración guardada", f"{saved}{note}")

    def write_run_config(self) -> Path:
        LAB_RUN_CONFIG.parent.mkdir(parents=True, exist_ok=True)
        LAB_RUN_CONFIG.write_text("# Parámetros actuales del laboratorio (generado por la interfaz).\n"
                                  + yaml.safe_dump(forms.clean_config(self.cfg), sort_keys=False, allow_unicode=True),
                                  encoding="utf-8")
        return LAB_RUN_CONFIG

    # ----------------------------------------------------------------------------------
    # Case and slice
    # ----------------------------------------------------------------------------------
    def refresh_cases(self) -> None:
        try:
            cases = list_cases(self.cfg["data_dir"])
        except OSError as exc:
            cases = []
            self.case_info.set(f"No se pudo leer la base: {exc}")
        self.case_combo.configure(values=[f"{case:03d}" for case in cases])
        if not cases:
            self.case_info.set("No hay casos en data_dir.")

    def load_selected_case(self) -> None:
        try:
            case = int(self.case_var.get())
        except ValueError:
            return
        self.token += 1
        token, data_dir = self.token, self.cfg["data_dir"]
        self.case_info.set(f"Cargando el caso {case:03d}…")
        self.app.set_status(f"Cargando el caso {case:03d}…", "running")
        future = self.executor.submit(load_case, case, data_dir)
        self.wait_for(future, lambda result: self.case_loaded(case, token, result))

    def case_loaded(self, case: int, token: int, result) -> None:
        if token != self.token:
            return
        if isinstance(result, Exception):
            self.case_info.set(f"No se pudo cargar: {result}")
            self.app.set_status("Error al cargar el caso", "error")
            return
        self.volume, labels, self.spacing = result
        self.labels = labels
        self.case_id = case
        self.engines.clear()
        self.pinned_engines = OrderedDict()
        depth = self.volume.shape[2]
        self.slice_scale.configure(to=depth - 1)
        self.slice_spin.configure(to=depth - 1)
        tumor = np.count_nonzero(labels == 2, axis=(0, 1))
        self.case_info.set(f"{depth} cortes (0–{depth - 1}) · {self.spacing[0]:.2f}×{self.spacing[1]:.2f}×"
                           f"{self.spacing[2]:.2f} mm")
        self.app.set_status(f"Caso {case:03d} cargado", "success")
        self.set_slice(int(np.argmax(tumor)) if tumor.any() else depth // 2)

    def set_slice(self, k: int) -> None:
        if self.volume is None:
            return
        k = int(min(max(k, 0), self.volume.shape[2] - 1))
        self.slice_var.set(k)
        self.slice_scale.set(k)
        self.request_compute()

    def on_slice_scale(self, value: str) -> None:
        if self.volume is None:
            return
        k = int(float(value))
        if k == self.slice_var.get():
            return
        self.slice_var.set(k)
        if self._slice_after is not None:
            self.after_cancel(self._slice_after)
        self._slice_after = self.after(120, self.request_compute)   # debounce while dragging

    def on_slice_spin(self) -> None:
        try:
            self.set_slice(int(self.slice_var.get()))
        except (tk.TclError, ValueError):
            pass

    def jump_largest(self) -> None:
        if self.labels is not None:
            self.set_slice(int(np.argmax(np.count_nonzero(self.labels == 2, axis=(0, 1)))))

    def jump_selected(self) -> None:
        path = Path(self.cfg["_output_dir"]) / "selected_cases_slices.csv"
        if self.case_id is None or not path.is_file():
            messagebox.showinfo("Sin selección", "No hay una selección 2D para este caso (results/selected_cases_slices.csv).")
            return
        rows = sorted(int(row["slice_index"]) for row in results.read_rows(path) if int(row["case_id"]) == self.case_id)
        if not rows:
            messagebox.showinfo("Sin selección", f"El caso {self.case_id:03d} no está en la selección actual.")
            return
        later = [k for k in rows if k > self.slice_var.get()]
        self.set_slice(later[0] if later else rows[0])

    # ----------------------------------------------------------------------------------
    # Stage computation (background thread, cached per slice and per stage)
    # ----------------------------------------------------------------------------------
    def wait_for(self, future: Future, callback) -> None:
        def check():
            if not future.done():
                self.after(30, check)
                return
            try:
                result = future.result()
            except Exception as exc:  # noqa: BLE001 - handed to the callback
                result = exc
            callback(result)
        self.after(30, check)

    def _engine(self, cache: OrderedDict, k: int, cfg: dict) -> StageEngine:
        key = (self.case_id, k)
        engine = cache.get(key)
        if engine is None:
            labels = self.labels[:, :, k]
            engine = StageEngine(self.volume[:, :, k], labels > 0, self.spacing, labels == 2)
            cache[key] = engine
            while len(cache) > 8:
                cache.popitem(last=False)
        cache.move_to_end(key)
        detector = cfg.get("detection", {})
        if (detector.get("enabled") and str(detector.get("method", "")).startswith("local_")
                and detector.get("context") and engine.context is None):
            from psib.explore.local_segmentation import context_from_volume
            engine.context = context_from_volume(self.volume, self.labels > 0, k, self.spacing)
        return engine

    def request_compute(self) -> None:
        self._slice_after = None
        if self.volume is None:
            return
        self.token += 1
        token, k = self.token, int(self.slice_var.get())
        cfg, pinned = copy.deepcopy(self.cfg), copy.deepcopy(self.pinned)
        self.app.set_status(f"Calculando el corte {k}…", "running")

        def compute():
            start = time.perf_counter()
            engine = self._engine(self.engines, k, cfg)
            stages = engine.run(cfg)
            computed = list(engine.computed)
            stages_a = None
            if pinned is not None:
                stages_a = self._engine(self.pinned_engines, k, pinned["cfg"]).run(pinned["cfg"])
            return stages, stages_a, computed, time.perf_counter() - start
        self.wait_for(self.executor.submit(compute), lambda result: self.computed(token, k, result))

    def computed(self, token: int, k: int, result) -> None:
        if token != self.token:
            return
        if isinstance(result, Exception):
            self.error_text.set(f"No se pudo calcular: {result}")
            self.error_label.pack(fill="x", pady=2, after=self.form_host)
            self.app.set_status("Parámetros inválidos", "error")
            return
        self.error_label.pack_forget()
        self.stages, self.stages_a, computed, seconds = result
        keys = [stage.key for stage in self.stages]
        if self.selected not in keys:
            self.selected = "detector" if "detector" in keys and self.selected == "threshold" else "result"
            self.show_stage_panel(self.selected)
        recomputed = ", ".join(STAGE_TITLES.get(key, key) for key in computed if key != "hu") or "ninguna (caché)"
        self.app.set_status(f"Corte {k} · recalculadas: {recomputed} · {seconds * 1000:.0f} ms", "success")
        self.redraw()

    # ----------------------------------------------------------------------------------
    # Stage panel (only the parameters of the selected stage)
    # ----------------------------------------------------------------------------------
    def show_stage_panel(self, key: str) -> None:
        self.selected = key
        for child in self.form_host.winfo_children():
            child.destroy()
        self.stage_title.set(f"Etapa: {STAGE_TITLES.get(key, key)}")
        help_text = forms.STAGE_HELP.get(key, "")
        if key in ("detector", "threshold") and self.cfg.get("detection", {}).get("enabled"):
            help_text += (" Con un detector activo, la tira muestra sus salidas; para editar el suavizado y el "
                          "realce, desactivalo un momento.")
        self.stage_help.set(help_text)
        fields = forms.LAB_FIELDS.get(key, [])
        self.form = None
        if fields:
            self.form = FieldForm(self.form_host, fields, forms.config_to_form(self.cfg, fields), self.on_form_change)
        else:
            wrap_label(self.form_host, "Esta etapa no tiene parámetros: es el resultado de las anteriores." if key == "result"
                       else "Sin parámetros.")
        self.update_stage_info()

    def on_form_change(self, values: dict) -> None:
        try:
            form = {**forms.config_to_form(self.cfg), **values}
            cfg = forms.form_to_config(self.cfg, form)
        except ValueError as exc:
            self.error_text.set(str(exc))
            self.error_label.pack(fill="x", pady=2, after=self.form_host)
            return
        self.error_label.pack_forget()
        detector_switched = bool(cfg.get("detection", {}).get("enabled")) != bool(self.cfg.get("detection", {}).get("enabled"))
        self.cfg = cfg
        self.update_source_text()
        self.update_diff()
        if detector_switched:
            self.show_stage_panel("detector" if cfg["detection"].get("enabled") else "threshold")
        self.request_compute()

    def update_stage_info(self) -> None:
        stage = self.stage(self.selected)
        if stage is None:
            self.stage_info.set("")
            return
        info, lines = stage.info, []
        liver = self.labels[:, :, int(self.slice_var.get())] > 0 if self.labels is not None else None
        if stage.key == "hu":
            lines.append(f"HU: {info['min_hu']:.0f} … {info['max_hu']:.0f}")
        elif stage.key in ("window", "denoise", "enhance") and liver is not None and liver.any():
            values = stage.image[liver]
            lines.append(f"Dentro del hígado: media {values.mean():.3f} · desvío {values.std():.3f}")
        elif stage.key == "edges":
            lines.append("Sin operador (pasa la imagen realzada)." if info.get("skipped") else
                         f"Operador {stage.params['operator']}" + (" · realce laplaciano aplicado" if info.get("sharpened")
                                                                   else " · solo inspección"))
        elif stage.key == "threshold":
            lines.append(f"Umbral T = {info['threshold']:.4f}" if info["threshold"] is not None
                         else f"Sin umbral: {info['empty_reason']}")
            lines.append(f"Máscara cruda: {info['pixels']} px")
        elif stage.key == "morphology":
            lines.append(f"Después de la morfología: {info['pixels']} px (quitados {info['removed']}, agregados {info['added']})")
        elif stage.key == "detector":
            lines.append(f"Detector {info.get('method')} · salidas: {', '.join(info.get('outputs', []))}")
        if stage.key in ("result", "morphology", "detector"):
            result = self.stage("result")
            if result is not None:
                r = result.info
                if "dice" in r:
                    lines.append(f"Dice {r['dice']:.3f} · IoU {r['iou']:.3f}")
                lines.append(f"Predicción {r['pixels']} px · referencia {r.get('reference_pixels', 0)} px")
                from scipy import ndimage
                lines.append(f"Lesiones predichas: {ndimage.label(result.mask, np.ones((3, 3), bool))[1]}")
        if self.stages_a is not None:
            a = next((s for s in self.stages_a if s.key == "result"), None)
            if a is not None and "dice" in a.info:
                lines.append(f"Variante A: Dice {a.info['dice']:.3f} · IoU {a.info['iou']:.3f}")
        self.stage_info.set("\n".join(lines))

    def stage(self, key: str, stages=None):
        stages = self.stages if stages is None else stages
        return next((s for s in stages or [] if s.key == key), None)

    # ----------------------------------------------------------------------------------
    # A/B comparison
    # ----------------------------------------------------------------------------------
    def pin(self) -> None:
        if self.stages is None:
            return
        self.pinned = {"cfg": copy.deepcopy(self.cfg)}
        self.pinned_engines = OrderedDict()
        self.stages_a = self.stages
        self.update_diff()
        self.redraw()

    def unpin(self) -> None:
        self.pinned, self.stages_a = None, None
        self.diff_text.set("Sin variante A.")
        self.redraw()

    def update_diff(self) -> None:
        if self.pinned is None:
            return
        diff = forms.config_differences(self.pinned["cfg"], self.cfg)
        self.diff_text.set("B (actual) cambia respecto de A:\n" + "\n".join(f"• {line}" for line in diff)
                           if diff else "A y B tienen los mismos parámetros: cambiá algo para comparar.")

    # ----------------------------------------------------------------------------------
    # Drawing
    # ----------------------------------------------------------------------------------
    def stage_image(self, stage, k: int) -> tuple[np.ndarray, tuple]:
        labels = self.labels[:, :, k]
        liver, reference = labels > 0, labels == 2
        rgb = render.stage_rgb(stage, liver, reference, show_reference=self.show_reference.get(),
                               show_prediction=self.show_prediction.get(), show_liver=self.show_liver.get(),
                               opacity=float(self.opacity.get()))
        box = render.crop_box(liver) if self.crop.get() else (slice(0, liver.shape[0]), slice(0, liver.shape[1]))
        return rgb[box].transpose(1, 0, 2), box

    def redraw(self) -> None:
        if self.stages is None or self.labels is None:
            return
        k = int(self.slice_var.get())
        self.draw_strip(k)
        stage = self.stage(self.selected) or self.stages[-1]
        image, box = self.stage_image(stage, k)
        title = f"Caso {self.case_id:03d} · corte {k} · {stage.title}"
        stage_a = self.stage(self.selected, self.stages_a) if self.stages_a is not None else None
        width = image.shape[1]
        if stage_a is not None:
            image_a, _ = self.stage_image(stage_a, k)
            image = render.side_by_side(image_a, image)
            title += "  ·  A (izquierda) vs B (derecha)"
            width = image_a.shape[1]
        hu = self.volume[:, :, k]

        def lookup(x: int, y: int) -> str | None:
            source, offset = stage, 0
            if stage_a is not None:
                if x < width:
                    source = stage_a
                elif x >= width + 6:
                    offset = width + 6
                else:
                    return None
            row, col = box[0].start + (x - offset), box[1].start + y
            if not (0 <= row < hu.shape[0] and 0 <= col < hu.shape[1]):
                return None
            text = f"Píxel ({row}, {col}) · HU {hu[row, col]:.0f}"
            if source.image is not None and source.key not in ("hu", "result"):
                text += f" · {source.title}: {float(source.image[row, col]):.4g}"
            if source.mask is not None:
                text += f" · máscara: {'sí' if source.mask[row, col] else 'no'}"
            return text
        self.viewer.show(Image.fromarray(image), title, lookup=lookup, smooth=False, keep_view=True)
        self.update_stage_info()

    def redraw_strip_only(self) -> None:
        if self.stages is not None and self.labels is not None:
            self.draw_strip(int(self.slice_var.get()))

    def draw_strip(self, k: int) -> None:
        canvas = self.strip
        canvas.delete("all")
        self.thumb_photos = []
        rows = [("B · actual" if self.stages_a is not None else "", self.stages)]
        if self.stages_a is not None:
            rows.insert(0, ("A · fijada", self.stages_a))
        # Thumbnails shrink to fit the strip; below 64 px the strip scrolls instead.
        count = max(len(stages) for _, stages in rows)
        available = canvas.winfo_width() - (24 if self.stages_a is not None else 8)
        size = int(max(64, min(THUMB, available / max(count, 1) - 12)))
        height = len(rows) * (size + 40) + 6
        canvas.configure(height=height)
        self.strip_boxes = []
        for r, (label, stages) in enumerate(rows):
            top = 4 + r * (size + 40)
            x = 8
            if label:
                canvas.create_text(x, top + size / 2, text=label, fill="#F5A524", angle=90,
                                   font=("Segoe UI", 9, "bold"))
                x += 16
            for stage in stages:
                image, _ = self.stage_image(stage, k)
                thumb = Image.fromarray(image)
                thumb.thumbnail((size, size), Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(thumb)
                self.thumb_photos.append(photo)
                selected = stage.key == self.selected
                canvas.create_rectangle(x - 3, top - 2, x + size + 3, top + size + 36,
                                        outline="#F5A524" if selected else "#24344F", width=2 if selected else 1,
                                        fill="#16243A" if selected else "")
                canvas.create_image(x + size / 2, top + size / 2, image=photo)
                canvas.create_text(x + size / 2, top + size + 10, text=stage.title, fill="#E6EDF6",
                                   font=("Segoe UI", 9, "bold"))
                canvas.create_text(x + size / 2, top + size + 25, text=self.short_info(stage), fill="#9FB0C6",
                                   font=("Segoe UI", 8))
                self.strip_boxes.append((x - 3, top - 2, x + size + 3, top + size + 36, stage.key))
                x += size + 12
        canvas.configure(scrollregion=(0, 0, max(x, canvas.winfo_width()), height))
        if x > canvas.winfo_width():
            self.strip_scroll.grid(row=1, column=0, sticky="ew")
        else:
            self.strip_scroll.grid_remove()
            canvas.xview_moveto(0)

    @staticmethod
    def short_info(stage) -> str:
        info = stage.info
        if stage.key == "threshold":
            return f"T = {info['threshold']:.3f}" if info.get("threshold") is not None else "sin umbral"
        if stage.key == "result" and "dice" in info:
            return f"Dice {info['dice']:.3f}"
        if stage.key == "edges":
            return "sin operador" if info.get("skipped") else stage.params.get("operator", "")
        if stage.key == "morphology":
            return f"{info['pixels']} px"
        if stage.key == "denoise":
            return str(stage.params.get("method", ""))
        if stage.key == "enhance":
            return str(stage.params.get("method", ""))
        if stage.key == "window":
            window = stage.params
            return f"{window.get('center')}/{window.get('width')}" if window.get("enabled", True) else "rango hígado"
        if stage.key == "detector":
            return str(info.get("method", ""))
        return ""

    def on_strip_click(self, event) -> None:
        x, y = self.strip.canvasx(event.x), self.strip.canvasy(event.y)
        for x0, y0, x1, y1, key in getattr(self, "strip_boxes", []):
            if x0 <= x <= x1 and y0 <= y <= y1:
                if key != self.selected:
                    self.show_stage_panel(key)
                    self.redraw()
                return

    # ----------------------------------------------------------------------------------
    # Tools
    # ----------------------------------------------------------------------------------
    def run_tool(self, spec: forms.ToolSpec, values: dict) -> bool:
        try:
            config = self.write_run_config() if spec.uses_config else None
            command = forms.build_tool_command(spec, values, config, console_python())
        except (OSError, ValueError) as exc:
            messagebox.showerror(spec.title, str(exc))
            return False
        output = Path(self.cfg["_output_dir"])
        run_id = values.get("ID de la corrida") or values.get("Corrida 2D")
        target = (output / spec.output / str(run_id)) if spec.output == "segmentation" and run_id else \
            (output / spec.output if spec.output else output)

        def finished(code: int) -> None:
            self.last_output = target if target.is_dir() else output
            if code == 0:
                self.log.append(f"Resultados en {self.last_output}", "success")
        self.log.append("> " + " ".join(Path(part).name if i < 2 else part for i, part in enumerate(command)))
        return self.app.start_task(Task(spec.key, f"{spec.title}…", command, owner="lab", on_done=finished))

    def open_last_output(self) -> None:
        folder = self.last_output or Path(self.cfg["_output_dir"])
        if folder.is_dir():
            os.startfile(folder)

    def close(self) -> None:
        self.token += 1
        self.executor.shutdown(wait=False, cancel_futures=True)


class ToolDialog(tk.Toplevel):
    """Arguments of one lab tool, then run it through the shared task runner."""

    def __init__(self, lab: LabMode, spec: forms.ToolSpec) -> None:
        super().__init__(lab)
        self.lab, self.spec = lab, spec
        self.title(spec.title)
        self.configure(background=BG)
        self.transient(lab.winfo_toplevel())
        self.resizable(True, False)
        frame = ttk.Frame(self, style="Panel.TFrame", padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text=spec.title, style="Title.TLabel").pack(anchor="w")
        ttk.Label(frame, text=spec.description, style="Body.TLabel", wraplength=420, justify="left").pack(
            fill="x", pady=(2, 8))
        ttk.Label(frame, text=f"Script: scripts/{spec.script}", style="Body.TLabel").pack(anchor="w")
        if spec.uses_config:
            ttk.Label(frame, text="Configuración: los parámetros actuales del laboratorio", style="Body.TLabel").pack(anchor="w")
        defaults = forms.tool_defaults(spec)
        if spec.key == "strip" and lab.case_id is not None:
            defaults.update({"Caso": str(lab.case_id), "Corte (índice base 0)": str(lab.slice_var.get())})
        grid = ttk.Frame(frame, style="Panel.TFrame")
        grid.pack(fill="x", pady=8)
        grid.columnconfigure(1, weight=1)
        self.vars: dict[str, tk.Variable] = {}
        for row, arg in enumerate(spec.args):
            label = arg.label + (" *" if arg.required else "")
            if arg.kind == "bool":
                var = tk.BooleanVar(value=bool(defaults.get(arg.label)))
                ttk.Checkbutton(grid, text=label, variable=var).grid(row=row, column=0, columnspan=3, sticky="w", pady=2)
            else:
                var = tk.StringVar(value="" if defaults.get(arg.label) is None else str(defaults.get(arg.label)))
                ttk.Label(grid, text=label, style="Body.TLabel").grid(row=row, column=0, sticky="w", pady=2)
                if arg.kind == "choice":
                    widget = ttk.Combobox(grid, textvariable=var, values=arg.choices, state="readonly")
                else:
                    widget = ttk.Entry(grid, textvariable=var, width=34)
                widget.grid(row=row, column=1, sticky="ew", padx=(8, 0))
                if arg.kind == "path":
                    ttk.Button(grid, text="…", width=3, style="Compact.TButton",
                               command=lambda v=var: self.browse(v)).grid(row=row, column=2, padx=(4, 0))
            self.vars[arg.label] = var
        buttons = ttk.Frame(frame, style="Panel.TFrame")
        buttons.pack(fill="x")
        ttk.Button(buttons, text="Ejecutar", style="Primary.TButton", command=self.run).pack(side="right")
        ttk.Button(buttons, text="Cerrar", style="Secondary.TButton", command=self.destroy).pack(side="right", padx=6)

    def browse(self, var: tk.StringVar) -> None:
        selected = filedialog.askopenfilename(parent=self, initialdir=str(forms.ROOT / "results"))
        if selected:
            var.set(selected)

    def run(self) -> None:
        values = {label: var.get() for label, var in self.vars.items()}
        if self.lab.run_tool(self.spec, values):
            self.destroy()
