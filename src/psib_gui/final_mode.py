"""«Flujo final del TPI»: fixed steps from the case choice to the 3D analysis.

The method is read-only here: it comes from a configuration file (config.yaml by default).
To try other parameters, use the Laboratorio and save a new configuration, then choose it in
the Método step.
"""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from psib.core.config import load_config
from psib.core.data_io import list_cases
from psib_gui import forms, results
from psib_gui.tasks import Task, console_python
from psib_gui.viewer import FileList, ImageViewer
from psib_gui.widgets import (CARD, CollapsibleSection, InfoButton, LogView, ScrollableFrame, fill_table, heading,
                              sortable_table, wrap_label)

ROOT = forms.ROOT
STEPS = ("Casos", "Método", "Ejecutar", "Resultados 2D", "Análisis 3D", "Extras")
RUN_CONFIG = forms.PROFILE_DIR / "final-run.yaml"
SAMPLE_DATA = ROOT / "data" / "Selected_database"   # «Casos a evaluar»: a sample of this folder
FULL_DATA = ROOT / "data" / "Task03_Liver"           # «Usar base de datos entera»: all of it


def script(name: str) -> str:
    return str(ROOT / "scripts" / "final" / name)


class FinalMode(ttk.Frame):
    def __init__(self, parent, app) -> None:
        super().__init__(parent, style="Panel.TFrame")
        self.app = app
        self.config_path = forms.FINAL_CONFIG
        self.cfg: dict = {}
        self.available: list[int] = []
        self.done = {step: False for step in STEPS}
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        left = ttk.Frame(self, style="Panel.TFrame", width=380)
        left.grid(row=0, column=0, sticky="nsew")
        left.grid_propagate(False)
        left.rowconfigure(1, weight=1)
        left.columnconfigure(0, weight=1)
        self.viewer = ImageViewer(self, readout=app.readout)
        self.viewer.grid(row=0, column=1, sticky="nsew")
        self.viewer.show_message("Flujo final del TPI.\n\nSeguí los pasos de la izquierda: elegí los casos, revisá el "
                                 "método y ejecutá. Las figuras y tablas de resultados se ven acá.")

        nav = ttk.Frame(left, style="Panel.TFrame", padding=(8, 8, 8, 4))
        nav.grid(row=0, column=0, sticky="ew")
        nav.columnconfigure((0, 1), weight=1, uniform="steps")
        self.step_buttons: dict[str, ttk.Button] = {}
        for index, step in enumerate(STEPS):
            button = ttk.Button(nav, style="Step.TButton", command=lambda s=step: self.show_step(s))
            button.grid(row=index // 2, column=index % 2, sticky="ew", padx=1, pady=1)
            self.step_buttons[step] = button
        host = ttk.Frame(left, style="Panel.TFrame")
        host.grid(row=1, column=0, sticky="nsew")
        host.rowconfigure(0, weight=1)
        host.columnconfigure(0, weight=1)
        self.pages: dict[str, ScrollableFrame] = {}
        for step in STEPS:
            page = ScrollableFrame(host)
            page.grid(row=0, column=0, sticky="nsew")
            page.grid_remove()
            self.pages[step] = page
        footer = ttk.Frame(left, style="Panel.TFrame", padding=(10, 4, 10, 10))
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(1, weight=1)
        self.back_button = ttk.Button(footer, text="◀ Anterior", style="Compact.TButton", command=lambda: self.move(-1))
        self.back_button.grid(row=0, column=0, sticky="w")
        self.next_button = ttk.Button(footer, text="Siguiente ▶", style="Primary.TButton", command=lambda: self.move(1))
        self.next_button.grid(row=0, column=1, sticky="e")

        self.build_cases(self.pages["Casos"].body)
        self.build_method(self.pages["Método"].body)
        self.build_run(self.pages["Ejecutar"].body)
        self.build_results(self.pages["Resultados 2D"].body)
        self.build_3d(self.pages["Análisis 3D"].body)
        self.build_extras(self.pages["Extras"].body)
        self.load_config_file(self.config_path)
        self.active = STEPS[0]
        self.show_step(STEPS[0])

    # ----------------------------------------------------------------------------------
    # Navigation
    # ----------------------------------------------------------------------------------
    def show_step(self, step: str) -> None:
        self.active = step
        for name, page in self.pages.items():
            page.grid() if name == step else page.grid_remove()
        self.refresh_step_labels()
        index = STEPS.index(step)
        self.back_button.configure(state="normal" if index else "disabled")
        self.next_button.configure(state="normal" if index < len(STEPS) - 1 else "disabled")
        if step == "Ejecutar":
            self.refresh_plan()
        elif step == "Resultados 2D":
            self.refresh_runs()
        elif step == "Análisis 3D":
            self.refresh_3d_run_label()

    def refresh_step_labels(self) -> None:
        for index, (step, button) in enumerate(self.step_buttons.items(), start=1):
            mark = "✓" if self.done[step] else str(index)
            button.configure(text=f"{mark}  {step}")
            button.state(["selected"] if step == self.active else ["!selected"])

    def move(self, direction: int) -> None:
        index = STEPS.index(self.active) + direction
        if 0 <= index < len(STEPS):
            self.show_step(STEPS[index])

    def wheel(self, event) -> bool:
        page = self.pages[self.active]
        if page.contains(self.winfo_containing(event.x_root, event.y_root)):
            page.scroll(event.delta)
            return True
        return False

    def title(self, parent, text: str, hint: str) -> None:
        heading(parent, text, info=hint, pady=(2, 6))

    def card(self, parent, title: str) -> tuple[ttk.Frame, tk.StringVar]:
        frame = ttk.Frame(parent, style="Card.TFrame", padding=10)
        frame.pack(fill="x", pady=(4, 6))
        ttk.Label(frame, text=title, style="CardTitle.TLabel").pack(anchor="w")
        text = tk.StringVar()
        label = ttk.Label(frame, textvariable=text, style="CardBody.TLabel", justify="left", wraplength=320)
        label.pack(fill="x", pady=(4, 0))
        label.bind("<Configure>", lambda e: label.configure(wraplength=max(e.width - 4, 80)), add="+")
        return frame, text

    # ----------------------------------------------------------------------------------
    # Step 1 · Casos
    # ----------------------------------------------------------------------------------
    def build_cases(self, parent) -> None:
        self.title(parent, "Paso 1 · Casos", "Cuántos casos y cortes evaluar, de data/Selected_database. Sin casos "
                   "marcados se toma una muestra al azar reproducible con la semilla. La selección se arma al "
                   "ejecutar; generarla ahora sirve para revisarla antes. «Usar base de datos entera» evalúa en "
                   "cambio toda data/Task03_Liver.")
        self.whole = False
        self.loading = False
        self.data_dir: Path | None = None
        grid = ttk.Frame(parent, style="Panel.TFrame")
        grid.pack(fill="x", pady=4)
        grid.columnconfigure(0, weight=1)
        self.n_cases, self.n_slices, self.seed = tk.StringVar(), tk.StringVar(), tk.StringVar()
        for row, (label, var, spin) in enumerate((("Casos a evaluar", self.n_cases, (1, 131)),
                                                  ("Cortes por caso (3–5)", self.n_slices, (3, 5)),
                                                  ("Semilla", self.seed, None))):
            ttk.Label(grid, text=label, style="Body.TLabel").grid(row=row, column=0, sticky="w", pady=2)
            widget = (ttk.Spinbox(grid, from_=spin[0], to=spin[1], textvariable=var, width=8) if spin
                      else ttk.Entry(grid, textvariable=var, width=10))
            widget.grid(row=row, column=1, sticky="e")
            var.trace_add("write", lambda *_a: self.on_sample_edit())
            if row == 0:
                self.case_spin = widget
        section = CollapsibleSection(parent, "Elegir casos específicos",
                                     info="Marcá casos con Ctrl/Shift. Si hay casos marcados, se usan en lugar de la "
                                          "muestra al azar (también para el 3D).")
        holder = ttk.Frame(section.body, style="Panel.TFrame")
        holder.pack(fill="x")
        self.case_list = tk.Listbox(holder, height=7, selectmode="extended", exportselection=False,
                                    relief="flat", highlightthickness=1, highlightbackground="#D7E0EC",
                                    selectbackground="#D9E7FA", selectforeground="#20334F", activestyle="none")
        scroll = ttk.Scrollbar(holder, orient="vertical", command=self.case_list.yview)
        self.case_list.configure(yscrollcommand=scroll.set)
        self.case_list.pack(side="left", fill="x", expand=True)
        scroll.pack(side="right", fill="y")
        self.case_list.bind("<<ListboxSelect>>", lambda _e: self.on_marked())
        ttk.Button(section.body, text="Quitar marcas", style="Compact.TButton",
                   command=lambda: (self.case_list.selection_clear(0, "end"), self.on_marked())).pack(fill="x", pady=4)
        ttk.Button(parent, text="Generar selección ahora (opcional)", style="Secondary.TButton",
                   command=self.generate_selection).pack(fill="x", pady=(8, 2))
        whole_row = ttk.Frame(parent, style="Panel.TFrame")
        whole_row.pack(fill="x", pady=2)
        ttk.Button(whole_row, text="Usar base de datos entera", style="Secondary.TButton",
                   command=self.use_whole_database).pack(side="left", fill="x", expand=True)
        InfoButton(whole_row, "Pasa a data/Task03_Liver (la base completa, 131 casos) y evalúa todos sus cortes con "
                   "hígado de referencia, sin selección, como en la competencia original. El Dice por caso suma "
                   "todos esos cortes; summary_tumor_slices.csv repite la cuenta solo con los cortes con tumor. "
                   "No se guardan figuras por corte. Tarda unos 15–20 minutos. Para volver a una muestra de "
                   "data/Selected_database, cambiá «Casos a evaluar» o marcá casos.").pack(side="left", padx=(6, 0))
        self.selection_text = tk.StringVar(value="")
        wrap_label(parent, textvariable=self.selection_text)

    # Data folder: a sample of Selected_database, or the whole Task03 database -------------
    @staticmethod
    def data_label(path: Path, count: int) -> str:
        path = Path(path).resolve()
        shown = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        return f"{shown} ({count} casos)"

    @staticmethod
    def short(item) -> str:
        item = Path(item).resolve()
        return str(item.relative_to(ROOT)) if item.is_relative_to(ROOT) else str(item)

    @staticmethod
    def cases_in(folder: Path) -> list[int]:
        try:
            return list_cases(folder) if Path(folder).is_dir() else []
        except Exception:  # noqa: BLE001 - an unreadable folder counts as empty
            return []

    def sample_dir(self) -> Path:
        """Selected_database when it has cases, else the configuration's own folder."""
        return SAMPLE_DATA if self.cases_in(SAMPLE_DATA) else Path(self.cfg["data_dir"])

    def set_data(self, folder: Path, whole: bool) -> None:
        self.data_dir, self.whole = Path(folder).resolve(), whole
        self.available = self.cases_in(self.data_dir)
        if hasattr(self, "config_label") and self.cfg:
            self.config_label.set(f"Archivo: {self.short(self.config_path)} · datos: "
                                  f"{self.data_label(self.data_dir, len(self.available))}")
        if hasattr(self, "run_button"):
            self.refresh_plan()

    def use_sample(self) -> None:
        self.set_data(self.sample_dir(), whole=False)
        self.selection_text.set("")

    def use_whole_database(self) -> None:
        if not self.cases_in(FULL_DATA):
            messagebox.showerror("Falta la base completa", f"No hay pares CT/máscara en:\n{FULL_DATA}")
            return
        self.loading = True
        try:
            self.case_list.selection_clear(0, "end")
            self.case_spin.configure(state="normal")
        finally:
            self.loading = False
        self.set_data(FULL_DATA, whole=True)
        self.selection_text.set(f"Base de datos entera: {self.data_label(FULL_DATA, len(self.available))}, todos "
                                "los cortes con hígado. Para volver a una muestra, cambiá «Casos a evaluar».")
        self.show_step("Ejecutar")

    def on_sample_edit(self) -> None:
        if not self.loading and self.whole:
            self.use_sample()

    def run_config(self, run: Path | None) -> Path:
        """The configuration a 2D run actually used (its data folder included)."""
        effective = run / "effective_config.yaml" if run is not None else None
        return effective if effective is not None and effective.is_file() else self.config_path

    def marked_cases(self) -> list[int]:
        return [int(self.case_list.get(i)) for i in self.case_list.curselection()]

    def on_marked(self) -> None:
        marked = self.marked_cases()
        if marked and self.whole:
            self.use_sample()
        self.case_spin.configure(state="disabled" if marked else "normal")
        if marked:
            self.n_cases.set(str(len(marked)))

    def selection_file(self) -> Path:
        name = "selected_all_liver_slices.csv" if self.whole else "selected_cases_slices.csv"
        return Path(self.cfg["_output_dir"]) / name

    def selection_values(self) -> tuple[int, int, int, list[int]]:
        if self.whole:
            return len(self.available), 0, 0, []
        marked = self.marked_cases()
        n_cases, slices, seed = forms.validate_selection(len(marked) if marked else self.n_cases.get(),
                                                         self.n_slices.get(), self.seed.get(),
                                                         len(self.available) or None)
        return n_cases, slices, seed, marked

    def write_run_config(self) -> Path:
        n_cases, slices, seed, marked = self.selection_values()
        overrides = forms.selection_overrides(n_cases, slices, seed, marked, self.whole)
        if self.data_dir is not None:
            overrides["data_dir"] = str(self.data_dir)
        return forms.write_run_config(self.config_path, RUN_CONFIG, overrides)

    def generate_selection(self) -> None:
        try:
            config = self.write_run_config()
        except ValueError as exc:
            messagebox.showerror("Selección inválida", str(exc))
            return

        def finished(code: int) -> None:
            path = self.selection_file()
            if code == 0 and path.is_file():
                rows = results.read_rows(path)
                cases = len({row["case_id"] for row in rows})
                self.selection_text.set(f"Selección lista: {cases} casos, {len(rows)} cortes "
                                        f"({path.name}). Se muestra a la derecha.")
                header, table_rows, total = results.read_table(path)
                self.viewer.show_table(header, table_rows, "Casos y cortes seleccionados", f"{path.name} · {total} filas")
                self.done["Casos"] = True
                self.refresh_step_labels()
        self.app.start_task(Task("selection", "Generando la selección de cortes…",
                                 [console_python(), script("select_slices_2d.py"), "--config", str(config)],
                                 owner="final", on_done=finished))

    # ----------------------------------------------------------------------------------
    # Step 2 · Método
    # ----------------------------------------------------------------------------------
    def build_method(self, parent) -> None:
        self.title(parent, "Paso 2 · Método", "El método del flujo final se lee del archivo de configuración y no "
                   "se edita acá. Para probar cambios, usá el Laboratorio y guardá una configuración nueva; "
                   "después elegila con «Usar otra configuración…».")
        _, self.method_text = self.card(parent, "Método elegido")
        self.method_warnings = ttk.Frame(parent, style="Panel.TFrame")
        self.method_warnings.pack(fill="x")
        self.config_label = tk.StringVar()
        wrap_label(parent, textvariable=self.config_label)
        ttk.Button(parent, text="Usar otra configuración…", style="Secondary.TButton",
                   command=self.choose_config).pack(fill="x", pady=2)
        ttk.Button(parent, text="Volver a config.yaml", style="Secondary.TButton",
                   command=lambda: self.load_config_file(forms.FINAL_CONFIG)).pack(fill="x", pady=2)
        ttk.Button(parent, text="Abrir este método en el Laboratorio", style="Secondary.TButton",
                   command=lambda: self.app.open_in_lab(self.config_path)).pack(fill="x", pady=2)

    def choose_config(self) -> None:
        selected = filedialog.askopenfilename(title="Configuración del flujo final",
                                              initialdir=str(ROOT / "config"),
                                              filetypes=(("YAML", "*.yaml *.yml"), ("Todos", "*.*")))
        if selected:
            self.load_config_file(Path(selected))

    def load_config_file(self, path: Path) -> None:
        try:
            cfg = load_config(path)
            available = list_cases(cfg["data_dir"])
        except Exception as exc:  # noqa: BLE001 - shown to the user
            messagebox.showerror("Configuración inválida", f"{path}\n\n{exc}")
            return
        self.config_path, self.cfg, self.available = Path(path), cfg, available
        selection = cfg.get("selection", {})
        sample = self.cases_in(self.sample_dir())
        self.loading = True
        try:
            self.n_cases.set(str(min(int(selection.get("n_cases", 10)), max(len(sample), 1))))
            self.n_slices.set(str(selection.get("slices_per_case", 5)))
            self.seed.set(str(selection.get("seed", 2026)))
            self.case_spin.configure(to=max(len(sample), 1))
            self.case_list.delete(0, "end")
            for case in sample:
                self.case_list.insert("end", f"{case:03d}")
        finally:
            self.loading = False
        self.on_marked()
        if str(selection.get("scope", "sample")).lower() == "all":
            self.set_data(Path(cfg["data_dir"]), whole=True)
        else:
            self.use_sample()
        lines, warnings = forms.method_summary(cfg)
        self.method_text.set("\n".join(lines))
        for child in self.method_warnings.winfo_children():
            child.destroy()
        for warning in warnings:
            wrap_label(self.method_warnings, warning, style="Warning.TLabel")
        if not warnings:
            wrap_label(self.method_warnings, "Configuración válida para el flujo final.", style="Good.TLabel")
        self.experimental = bool(cfg.get("detection", {}).get("enabled"))
        folder = self.data_dir or Path(cfg["data_dir"])
        self.config_label.set(f"Archivo: {self.short(path)} · datos: {self.data_label(folder, len(self.available))}")
        self.done["Método"] = not self.experimental
        if hasattr(self, "run_button"):
            self.refresh_plan()
        self.refresh_step_labels() if hasattr(self, "active") else None

    # ----------------------------------------------------------------------------------
    # Step 3 · Ejecutar
    # ----------------------------------------------------------------------------------
    def build_run(self, parent) -> None:
        self.title(parent, "Paso 3 · Ejecutar", "Arma la selección de cortes, segmenta cada corte con el método del "
                   "paso 2 y guarda métricas y figuras en una carpeta nueva de results/segmentation.")
        _, self.plan_text = self.card(parent, "Se va a ejecutar")
        self.run_button = ttk.Button(parent, text="▶  Ejecutar el flujo 2D", style="Primary.TButton",
                                     command=self.run_2d)
        self.run_button.pack(fill="x", pady=(6, 3))
        ttk.Button(parent, text="■  Cancelar la tarea en curso", style="Compact.TButton",
                   command=self.app.cancel_task).pack(fill="x")
        ttk.Label(parent, text="Registro", style="Sub.TLabel").pack(anchor="w", pady=(8, 2))
        self.log = LogView(parent, height=14)
        self.log.pack(fill="both", expand=True)

    def refresh_plan(self) -> None:
        try:
            n_cases, slices, seed, marked = self.selection_values()
            lines = forms.run_plan_lines(self.cfg, n_cases, slices, seed, marked, self.config_path.name,
                                         whole=self.whole, available=len(self.available))
            lines.insert(1, f"• Datos: {self.data_label(self.data_dir, len(self.available))}")
        except ValueError as exc:
            lines = [f"Revisá el paso 1: {exc}"]
        if getattr(self, "experimental", False):
            lines.append("⚠ La configuración activa un detector experimental: elegí otra en el paso 2.")
        self.plan_text.set("\n".join(lines))
        self.run_button.configure(state="disabled" if getattr(self, "experimental", False) else "normal")

    def run_2d(self) -> None:
        try:
            config = self.write_run_config()
        except ValueError as exc:
            messagebox.showerror("Selección inválida", str(exc))
            return
        self.viewer.show_message("La corrida está en curso: el progreso se ve en el registro.")

        def finished(code: int) -> None:
            if code != 0:
                return
            self.done["Casos"] = self.done["Ejecutar"] = True
            runs = results.completed_runs(Path(self.cfg["_output_dir"]))
            self.show_step("Resultados 2D")
            if runs:
                self.select_run(runs[0])
        self.app.start_task(Task("run2d", "Ejecutando el flujo 2D…",
                                 [console_python(), script("run_tpi.py"), "--config", str(config)],
                                 owner="final", on_done=finished))

    # ----------------------------------------------------------------------------------
    # Step 4 · Resultados 2D
    # ----------------------------------------------------------------------------------
    def build_results(self, parent) -> None:
        self.title(parent, "Paso 4 · Resultados 2D", "Métricas por caso de una corrida completada, con la fila de "
                   "media al final, y sus figuras.")
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x")
        ttk.Label(row, text="Corrida", style="Body.TLabel").pack(side="left")
        self.run_var = tk.StringVar()
        self.run_combo = ttk.Combobox(row, textvariable=self.run_var, state="readonly")
        self.run_combo.pack(side="left", fill="x", expand=True, padx=(6, 0))
        self.run_combo.bind("<<ComboboxSelected>>", lambda _e: self.show_run())
        _, self.summary_text = self.card(parent, "Resumen")
        self.case_section = CollapsibleSection(parent, "Tabla por caso (Dice, precisión, tamaños)", expanded=True,
                                               info="Medianas: lesiones de 10–20 mm; grandes: ≥ 20 mm (diámetro "
                                                    "axial máximo). «a/b» = cubiertas ≥ 50 % / total. La última "
                                                    "fila es la media.")
        self.case_table = sortable_table(self.case_section.body, (("case", "Caso", 45), ("dice", "Dice", 52),
                                                                  ("prec", "Precisión", 62), ("medium", "Medianas", 70),
                                                                  ("large", "Grandes", 70)), height=8)
        buttons = ttk.Frame(parent, style="Panel.TFrame")
        buttons.pack(fill="x", pady=2)
        self.sizes_button = ttk.Button(buttons, text="Calcular por tamaño", style="Compact.TButton",
                                       command=self.compute_sizes)
        self.sizes_button.pack(side="left", fill="x", expand=True)
        ttk.Button(buttons, text="Exportar CSV", style="Compact.TButton",
                   command=self.export_table).pack(side="left", fill="x", expand=True, padx=3)
        ttk.Button(buttons, text="Abrir carpeta", style="Compact.TButton",
                   command=lambda: self.open_folder(self.current_run())).pack(side="left", fill="x", expand=True)
        ttk.Label(parent, text="Figuras y tablas", style="Sub.TLabel").pack(anchor="w", pady=(6, 2))
        self.note = tk.StringVar(value="Elegí una figura para verla a la derecha.")
        self.files_2d = FileList(parent, self.viewer, self.note)
        self.files_2d.pack(fill="both", expand=True)
        wrap_label(parent, textvariable=self.note)

    def refresh_runs(self, select: Path | None = None) -> None:
        from psib.final.run_summary import list_runs
        try:
            self.runs = [run for run in list_runs(Path(self.cfg["_output_dir"])) if run["kind"] == "2D"]
        except (OSError, ValueError, KeyError) as exc:
            self.summary_text.set(f"No se pudieron listar las corridas: {exc}")
            return
        labels = [run["label"] for run in self.runs]
        self.run_combo.configure(values=labels)
        if select is not None:
            label = next((run["label"] for run in self.runs if run["path"] == select), None)
            if label:
                self.run_var.set(label)
        if labels and self.run_var.get() not in labels:
            self.run_var.set(labels[0])
        if not labels:
            self.summary_text.set("Todavía no hay corridas completadas: ejecutá el paso 3.")
            return
        self.show_run()

    def select_run(self, run_dir: Path) -> None:
        self.refresh_runs(select=run_dir)

    def current_run(self) -> Path | None:
        for run in getattr(self, "runs", []):
            if run["label"] == self.run_var.get():
                return run["path"]
        return None

    def show_run(self) -> None:
        from psib.final.run_summary import case_table
        run = self.current_run()
        if run is None:
            return
        try:
            table, info = case_table(run)
        except (OSError, ValueError, KeyError) as exc:
            self.summary_text.set(f"No se pudo leer la corrida: {exc}")
            return
        self.table_frame = table

        def counts(row, key):
            total = row[f"{key}_total"]
            try:
                total = int(total)
            except (TypeError, ValueError):
                return "—"
            return f"{int(row[f'{key}_covered'])}/{total}" if total else "0"
        rows = []
        for index, row in table.iterrows():
            last = index == len(table) - 1
            rows.append(("Media" if last else f"{int(row['case_id']):03d}", results.fmt(row["case_dice"], 3),
                         results.fmt(row["precision"], 3), counts(row, "medium"), counts(row, "large")))
        fill_table(self.case_table, rows, mean_last=True)
        mean = table.iloc[-1]
        lines = [f"{run.name} · {info['n_cases']} casos",
                 f"Dice medio por caso {results.fmt(mean.case_dice, 3)} · precisión {results.fmt(mean.precision, 3)}"]
        if info["has_sizes"]:
            for key, label in (("medium", "Medianas (10–20 mm)"), ("large", "Grandes (≥ 20 mm)")):
                total, covered = int(mean[f"{key}_total"]), int(mean[f"{key}_covered"])
                rate = f" ({100 * covered / total:.0f} %)" if total else ""
                lines.append(f"{label}: {covered}/{total} cubiertas{rate} · Dice lesión {results.fmt(mean[f'{key}_dice'], 2)}")
        else:
            lines.append("Por tamaño: todavía no calculado (botón «Calcular por tamaño»).")
        self.summary_text.set("\n".join(lines))
        self.sizes_button.configure(state="disabled" if info["has_sizes"] else "normal")
        self.files_2d.load(run)
        self.done["Resultados 2D"] = True
        self.refresh_step_labels()

    def compute_sizes(self) -> None:
        run = self.current_run()
        if run is None:
            return
        command = [console_python(), script("analyze_lesion_sizes_2d.py"), "--config", str(self.run_config(run)),
                   "--run-id", run.name, "--configuration-id", "cfg_000"]
        self.app.start_task(Task("sizes", f"Midiendo lesiones de {run.name}…", command, owner="final",
                                 on_done=lambda code: self.show_run() if code == 0 else None))

    def export_table(self) -> None:
        run, table = self.current_run(), getattr(self, "table_frame", None)
        if run is None or table is None:
            return
        path = run / "case_summary.csv"
        table.to_csv(path, index=False)
        self.log.append(f"Tabla por caso guardada en {path}")
        messagebox.showinfo("Tabla exportada", f"Guardada en:\n{path}")

    # ----------------------------------------------------------------------------------
    # Step 5 · Análisis 3D
    # ----------------------------------------------------------------------------------
    def build_3d(self, parent) -> None:
        self.title(parent, "Paso 5 · Análisis 3D", "«Medir la referencia» describe los tumores de referencia en 3D. "
                   "«Segmentar en 3D» aplica el método a todos los cortes de cada volumen y compara por vóxel y por "
                   "lesión. Se usan los casos marcados en el paso 1, o todos los de la corrida.")
        self.run_3d_text = tk.StringVar()
        wrap_label(parent, textvariable=self.run_3d_text)
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=2)
        ttk.Label(row, text="Procesos en paralelo", style="Body.TLabel").pack(side="left")
        self.workers = tk.StringVar(value=str(max(1, min(4, (os.cpu_count() or 2) - 1))))
        ttk.Spinbox(row, from_=1, to=max(os.cpu_count() or 1, 1), textvariable=self.workers, width=5).pack(side="right")
        buttons = ttk.Frame(parent, style="Panel.TFrame")
        buttons.pack(fill="x", pady=2)
        ttk.Button(buttons, text="Medir la referencia 3D", style="Compact.TButton",
                   command=self.run_reference_3d).pack(side="left", fill="x", expand=True)
        ttk.Button(buttons, text="Segmentar en 3D", style="Compact.TButton",
                   command=self.run_prediction_3d).pack(side="left", fill="x", expand=True, padx=(4, 0))
        viewer_row = ttk.Frame(parent, style="Panel.TFrame")
        viewer_row.pack(fill="x", pady=(6, 2))
        ttk.Label(viewer_row, text="Caso", style="Body.TLabel").pack(side="left")
        self.view3d_case = tk.StringVar()
        self.view3d_combo = ttk.Combobox(viewer_row, textvariable=self.view3d_case, width=6,
                                         postcommand=self.fill_view3d_cases)
        self.view3d_combo.pack(side="left", padx=4)
        self.view3d_prediction = tk.BooleanVar(value=True)
        ttk.Checkbutton(viewer_row, text="con predicción", variable=self.view3d_prediction).pack(side="left")
        self.view3d_button = ttk.Button(viewer_row, text="Ver en 3D interactivo", style="Compact.TButton",
                                        command=self.open_view3d)
        self.view3d_button.pack(side="right")
        ttk.Label(parent, text="Segmentación 3D vs referencia", style="Sub.TLabel").pack(anchor="w", pady=(8, 0))
        self.prediction_table = sortable_table(parent, (("case", "Caso", 42), ("dice", "Dice 3D", 55),
                                                        ("ref", "Vol. ref.", 58), ("pred", "Vol. pred.", 62),
                                                        ("cov", "Cubiertas", 64), ("fp", "FP", 34)), height=6)
        self.prediction_summary = tk.StringVar(value="Sin segmentación 3D todavía.")
        wrap_label(parent, textvariable=self.prediction_summary)
        ttk.Label(parent, text="Referencia 3D (doble clic: superficie)", style="Sub.TLabel").pack(anchor="w", pady=(8, 0))
        self.reference_table = sortable_table(parent, (("case", "Caso", 42), ("n", "Lesiones", 58), ("ge10", "≥10 mm", 52),
                                                       ("vol", "Vol. cm³", 62), ("diam", "Diám. máx.", 70)), height=6)
        self.reference_table.bind("<Double-1>", self.show_surface)
        ttk.Label(parent, text="Archivos del análisis", style="Sub.TLabel").pack(anchor="w", pady=(8, 2))
        self.note_3d = tk.StringVar(value="")
        self.files_3d = FileList(parent, self.viewer, self.note_3d, height=6)
        self.files_3d.pack(fill="both", expand=True)
        wrap_label(parent, textvariable=self.note_3d)
        output = Path(load_config(forms.FINAL_CONFIG)["_output_dir"])
        latest = results.latest_output(output / "morphology_3d")
        if latest is not None and (latest / "morphology_3d_per_case.csv").is_file():
            self.load_reference_3d(latest, show_files=False)

    def refresh_3d_run_label(self) -> None:
        run = self.current_run() or next(iter(results.completed_runs(Path(self.cfg["_output_dir"]))), None)
        self.run_3d_text.set(f"Corrida 2D usada: {run.name}" if run else
                             "Ejecutá primero el flujo 2D (paso 3): el 3D usa su configuración.")

    def cases_for_3d(self, run: Path | None) -> list[int]:
        marked = self.marked_cases()
        if run is None:
            return marked
        run_cases = sorted({int(row["case_id"]) for row in results.read_rows(run / "selected_cases_slices.csv")})
        return [case for case in marked if case in run_cases] or run_cases

    def run_reference_3d(self) -> None:
        try:
            config = self.write_run_config()
        except ValueError as exc:
            messagebox.showerror("Selección inválida", str(exc))
            return
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        output = Path(self.cfg["_output_dir"]) / "morphology_3d" / run_id
        command = [console_python(), script("analyze_morphology_3d.py"), "--config", str(config), "--run-id", run_id]
        if self.marked_cases():
            command += ["--cases", *map(str, self.marked_cases())]
        self.app.start_task(Task("reference3d", "Midiendo la referencia 3D…", command, owner="final",
                                 on_done=lambda code: self.load_reference_3d(output) if code == 0 else None))

    def run_prediction_3d(self) -> None:
        self.refresh_runs()
        run = self.current_run()
        if run is None:
            messagebox.showinfo("Sin corrida 2D", "Primero ejecutá el flujo 2D (paso 3).")
            return
        try:
            cases = self.cases_for_3d(run)
            workers = max(1, int(self.workers.get()))
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("Corrida inválida", str(exc))
            return
        minutes = len(cases) * 15 / 60 / workers
        if not messagebox.askokcancel("Segmentar en 3D", f"Corrida {run.name}: se segmentan todos los cortes de "
                                      f"{len(cases)} casos con {workers} procesos (≈ {max(minutes, 1):.0f} min).\n\n"
                                      "Para menos casos, marcalos en el paso 1."):
            return
        name = "morphology3d_prediction_" + datetime.now().strftime("%Y%m%d-%H%M%S")
        command = [console_python(), script("evaluate_morphology_3d.py"), "--config", str(self.run_config(run)),
                   "--run-id", run.name, "--configuration-id", "cfg_000", "--output-name", name,
                   "--workers", str(workers), "--cases", *map(str, cases)]
        self.app.start_task(Task("prediction3d", f"Segmentando {len(cases)} volúmenes…", command, owner="final",
                                 on_done=lambda code: self.load_prediction_3d(run / name) if code == 0 else None))

    def load_reference_3d(self, output: Path, show_files: bool = True) -> None:
        try:
            fill_table(self.reference_table, results.reference_3d_rows(output))
        except (OSError, ValueError, KeyError) as exc:
            self.log.append(f"No se pudo leer la referencia 3D: {exc}")
            return
        self.reference_output = output
        if show_files:
            self.files_3d.load(output)
            self.done["Análisis 3D"] = True
            self.refresh_step_labels()

    def load_prediction_3d(self, output: Path) -> None:
        try:
            rows, lines = results.prediction_3d_rows(output)
        except (OSError, ValueError, KeyError) as exc:
            self.log.append(f"No se pudo leer la segmentación 3D: {exc}")
            return
        fill_table(self.prediction_table, rows)
        self.prediction_summary.set("Por tamaño (diámetro axial máximo):\n" + "\n".join(lines) if lines else "")
        self.files_3d.load(output)
        self.done["Análisis 3D"] = True
        self.refresh_step_labels()

    def fill_view3d_cases(self) -> None:
        try:
            cases = self.cases_for_3d(self.current_run())
        except (OSError, ValueError, KeyError):
            cases = []
        self.view3d_combo.configure(values=[f"{case:03d}" for case in cases])

    def open_view3d(self) -> None:
        """Compute the meshes of one case in a background thread, then open the rotatable window."""
        import threading
        from psib_gui.view3d import Surface3DWindow, case_meshes
        try:
            case = int(self.view3d_case.get())
        except ValueError:
            messagebox.showinfo("Vista 3D", "Elegí o escribí un número de caso.")
            return
        run = self.current_run() if self.view3d_prediction.get() else None
        if self.view3d_prediction.get() and run is None:
            messagebox.showinfo("Vista 3D", "Para ver la predicción hace falta una corrida 2D (paso 3). "
                                "Destildá «con predicción» para ver solo la referencia.")
            return
        data_dir = Path(load_config(self.run_config(run))["data_dir"]) if run is not None else             (self.data_dir or Path(self.cfg["data_dir"]))
        state: dict = {}
        self.view3d_button.state(["disabled"])
        self.app.set_status(f"Preparando la vista 3D del caso {case:03d}…", "running")

        def work() -> None:
            try:
                state["result"] = case_meshes(case, data_dir, run,
                                              progress=lambda text: state.__setitem__("progress", text))
            except Exception as exc:  # noqa: BLE001 - reported in the GUI
                state["error"] = exc

        def check() -> None:
            if "result" not in state and "error" not in state:
                if "progress" in state:
                    self.app.set_status(state["progress"], "running")
                self.after(200, check)
                return
            self.view3d_button.state(["!disabled"])
            if "error" in state:
                self.app.set_status("No se pudo armar la vista 3D", "error")
                messagebox.showerror("Vista 3D", str(state["error"]))
                return
            self.app.set_status(f"Vista 3D del caso {case:03d} lista", "success")
            Surface3DWindow(self.winfo_toplevel(), state["result"])

        threading.Thread(target=work, daemon=True).start()
        self.after(200, check)

    def show_surface(self, _event=None) -> None:
        selected = self.reference_table.selection()
        output = getattr(self, "reference_output", None)
        if not selected or output is None:
            return
        case = self.reference_table.set(selected[0], "case")
        path = output / f"case_{case}_surface_3d.png"
        if path.is_file():
            from PIL import Image
            with Image.open(path) as source:
                self.viewer.show(source.convert("RGB"), f"Caso {case} · superficie 3D")
        else:
            self.viewer.show_message(f"No existe la superficie 3D del caso {case}.")

    # ----------------------------------------------------------------------------------
    # Step 6 · Extras
    # ----------------------------------------------------------------------------------
    def build_extras(self, parent) -> None:
        self.title(parent, "Paso 6 · Extras", "Análisis complementarios sobre la selección actual de cortes (la última "
                   "generada en el paso 1 o por la última corrida).")
        for key, title, text in (
                ("features", "Texturas GLCM", "Contraste, homogeneidad, energía y correlación del tumor y del hígado "
                 "sano en cada corte seleccionado."),
                ("compression", "Compresión", "JPEG-like (DCT 8×8) con varias calidades: tamaño, PSNR, SSIM y efecto "
                 "sobre la segmentación. Tarda varios minutos con muchos cortes."),
                ("reconstruction", "Reconstrucción simulada", "Retroproyección filtrada de la ROI hepática con "
                 "distinta cantidad de proyecciones y su efecto sobre la segmentación.")):
            frame = ttk.Frame(parent, style="Card.TFrame", padding=8)
            frame.pack(fill="x", pady=3)
            heading(frame, title, info=text, style="CardTitle.TLabel", background=CARD, pady=(0, 4))
            ttk.Button(frame, text=f"Ejecutar {title.lower()}", style="Compact.TButton",
                       command=lambda k=key: self.run_extra(k)).pack(fill="x")
        ttk.Label(parent, text="Archivos", style="Sub.TLabel").pack(anchor="w", pady=(8, 2))
        self.note_extra = tk.StringVar(value="")
        self.files_extra = FileList(parent, self.viewer, self.note_extra, height=7)
        self.files_extra.pack(fill="both", expand=True)
        wrap_label(parent, textvariable=self.note_extra)
        ttk.Button(parent, text="Abrir carpeta", style="Compact.TButton",
                   command=lambda: self.open_folder(self.files_extra.folder)).pack(fill="x", pady=4)

    def run_extra(self, key: str) -> None:
        output = Path(self.cfg["_output_dir"])
        if not (output / "selected_cases_slices.csv").is_file():
            messagebox.showinfo("Falta la selección", "Generá la selección (paso 1) o ejecutá el flujo 2D primero.")
            return
        try:
            config = self.write_run_config()
        except ValueError as exc:
            messagebox.showerror("Selección inválida", str(exc))
            return
        if key == "features":
            command, result = [console_python(), script("extract_features.py"), "--config", str(config)], output / "features"
        else:
            run_id = datetime.now().strftime("gui-%Y%m%d-%H%M%S")
            name = "run_compression.py" if key == "compression" else "run_reconstruction.py"
            command = [console_python(), script(name), "--config", str(config), "--run-id", run_id]
            result = output / key / run_id
        labels = {"features": "Extrayendo texturas…", "compression": "Experimento de compresión…",
                  "reconstruction": "Reconstrucción simulada…"}

        def finished(code: int) -> None:
            if code == 0 and result.is_dir():
                self.files_extra.load(result)
                self.done["Extras"] = True
                self.refresh_step_labels()
        self.app.start_task(Task(key, labels[key], command, owner="final", on_done=finished))

    @staticmethod
    def open_folder(folder: Path | None) -> None:
        if folder and Path(folder).is_dir():
            os.startfile(folder)  # Windows
