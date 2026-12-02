"""Main window: home screen, the two modes (Flujo final / Laboratorio) and the status bar."""
from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox, ttk

from psib_gui import forms
from psib_gui.tasks import Task, TaskRunner
from psib_gui.widgets import BG, configure_styles, wrap_label

ROOT = forms.ROOT


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.runner = TaskRunner(ROOT)
        self.modes: dict[str, ttk.Frame] = {}
        self.current_mode = "home"
        root.title("PSIB · TPI · Segmentación de tumores hepáticos")
        root.geometry("1320x820")
        root.minsize(1060, 660)
        root.configure(background=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        configure_styles(root)
        self.icons = self.load_icons()
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        header = ttk.Frame(root, style="Header.TFrame", padding=(12, 8))
        header.grid(row=0, column=0, sticky="ew")
        if self.icons and self.icons.get("logo") is not None:
            ttk.Label(header, image=self.icons["logo"], style="Header.TLabel").pack(side="left", padx=(0, 8))
        ttk.Label(header, text="PSIB · TPI", style="Header.TLabel").pack(side="left")
        ttk.Label(header, text="  Segmentación de tumores hepáticos en TC", style="HeaderSub.TLabel").pack(side="left")
        self.mode_buttons: dict[str, ttk.Button] = {}
        for key, text in (("lab", "Laboratorio"), ("final", "Flujo final"), ("home", "Inicio")):
            button = ttk.Button(header, text=text, style="Mode.TButton", command=lambda k=key: self.show_mode(k))
            button.pack(side="right", padx=2)
            self.mode_buttons[key] = button

        self.body = ttk.Frame(root, style="Panel.TFrame")
        self.body.grid(row=1, column=0, sticky="nsew")
        self.body.rowconfigure(0, weight=1)
        self.body.columnconfigure(0, weight=1)

        status = ttk.Frame(root, style="StatusBar.TFrame", padding=(10, 4))
        status.grid(row=2, column=0, sticky="ew")
        self.readout_text = tk.StringVar(value="")
        ttk.Label(status, textvariable=self.readout_text, style="StatusBar.TLabel").pack(side="left")
        self.status_pill = ttk.Frame(status, style="StatusReady.TFrame", padding=(8, 2))
        self.status_pill.pack(side="right")
        self.status_text = tk.StringVar(value="Listo")
        self.status_label = ttk.Label(self.status_pill, textvariable=self.status_text, style="StatusReady.TLabel")
        self.status_label.pack(side="left")
        self.progress = ttk.Progressbar(status, mode="indeterminate", length=120, style="Run.Horizontal.TProgressbar")
        self.cancel_button = ttk.Button(status, text="Cancelar", style="Compact.TButton", command=self.cancel_task)

        self.home = self.build_home(self.body)
        self.home.grid(row=0, column=0, sticky="nsew")
        root.bind_all("<MouseWheel>", self.on_wheel, add="+")
        self.show_mode("home")

    # ----------------------------------------------------------------------------------
    def load_icons(self) -> dict | None:
        try:
            from psib.app_icon import load_icon_images
            icons = load_icon_images(ROOT, lambda path: tk.PhotoImage(master=self.root, file=str(path)),
                                     warning_callback=lambda _message: None)
            if icons is None:
                return None
            self.root.iconphoto(True, *icons["window"])
            if sys.platform == "win32":
                try:
                    self.root.iconbitmap(str(icons["ico"]))
                except tk.TclError:
                    pass
            return {"logo": icons["logo"].subsample(3, 3), "refs": icons}
        except Exception:  # noqa: BLE001 - the icon is optional
            return None

    def build_home(self, parent) -> ttk.Frame:
        frame = ttk.Frame(parent, style="Panel.TFrame", padding=40)
        frame.columnconfigure((0, 1), weight=1, uniform="cards")
        ttk.Label(frame, text="¿Qué querés hacer?", style="BigTitle.TLabel").grid(row=0, column=0, columnspan=2,
                                                                               sticky="w", pady=(0, 4))
        intro = ttk.Label(frame, style="Body.TLabel", wraplength=900, justify="left", text=(
            "El trabajo tiene dos partes separadas. El flujo final es el método elegido (ventana HU, suavizado "
            "gaussiano, Otsu y morfología) con su evaluación 2D y 3D. El laboratorio es para mirar un corte paso a "
            "paso y probar filtros, umbrales y detectores sin tocar el flujo final."))
        intro.grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 24))
        cards = (
            ("final", "Flujo final del TPI", "Elegir casos → revisar el método → ejecutar → resultados 2D, análisis 3D "
             "y extras (texturas, compresión, reconstrucción). Reproduce las cifras del informe.",
             "Ir al flujo final"),
            ("lab", "Laboratorio de imágenes", "Tira de etapas de un corte (original, ventana, suavizado, realce, "
             "bordes, umbral, morfología, resultado), comparación A/B, presets, detectores experimentales y todas "
             "las herramientas exploratorias.", "Abrir el laboratorio"))
        for column, (key, title, text, button) in enumerate(cards):
            card = ttk.Frame(frame, style="Card.TFrame", padding=22)
            card.grid(row=2, column=column, sticky="nsew", padx=(0 if column == 0 else 12, 12 if column == 0 else 0))
            ttk.Label(card, text=title, style="CardTitle.TLabel", font=("Segoe UI", 15, "bold")).pack(anchor="w")
            label = ttk.Label(card, text=text, style="CardBody.TLabel", wraplength=420, justify="left")
            label.pack(fill="x", pady=(8, 16))
            label.bind("<Configure>", lambda e, w=label: w.configure(wraplength=max(e.width - 4, 120)), add="+")
            ttk.Button(card, text=button, style="Primary.TButton", command=lambda k=key: self.show_mode(k)).pack(anchor="w")
        tip = ttk.Label(frame, style="Body.TLabel", wraplength=900, justify="left", text=(
            "Para llevar algo del laboratorio al flujo final: Laboratorio → «Guardar como configuración…», y después "
            "Flujo final → Método → «Usar otra configuración…». Los scripts equivalentes están en scripts/final y "
            "scripts/explore."))
        tip.grid(row=3, column=0, columnspan=2, sticky="w", pady=(24, 0))
        return frame

    def mode(self, key: str) -> ttk.Frame:
        """Modes are built the first time they are opened (the lab loads nothing until then)."""
        if key not in self.modes:
            self.set_status("Abriendo…", "running")
            self.root.update_idletasks()
            if key == "final":
                from psib_gui.final_mode import FinalMode
                self.modes[key] = FinalMode(self.body, self)
            else:
                from psib_gui.lab_mode import LabMode
                self.modes[key] = LabMode(self.body, self)
            self.modes[key].grid(row=0, column=0, sticky="nsew")
            self.set_status("Listo", "ready")
        return self.modes[key]

    def show_mode(self, key: str) -> None:
        if key == "home":
            for frame in self.modes.values():
                frame.grid_remove()
            self.home.grid()
        else:
            self.home.grid_remove()
            target = self.mode(key)
            for name, frame in self.modes.items():
                frame.grid() if name == key else frame.grid_remove()
            target.tkraise()
        self.current_mode = key
        for name, button in self.mode_buttons.items():
            button.state(["selected"] if name == key else ["!selected"])

    def open_in_lab(self, config_path: Path) -> None:
        lab = self.mode("lab")
        lab.load_file(Path(config_path))
        self.show_mode("lab")

    def on_wheel(self, event) -> None:
        frame = self.modes.get(self.current_mode)
        if frame is not None and hasattr(frame, "wheel"):
            frame.wheel(event)

    # ----------------------------------------------------------------------------------
    # Status and tasks
    # ----------------------------------------------------------------------------------
    def readout(self, text: str) -> None:
        self.readout_text.set(text)

    def set_status(self, text: str, state: str = "ready") -> None:
        self.status_text.set(text)
        name = state.title()
        self.status_pill.configure(style=f"Status{name}.TFrame")
        self.status_label.configure(style=f"Status{name}.TLabel")

    def log_for(self, task: Task):
        mode = self.modes.get(task.owner)
        return getattr(mode, "log", None)

    def start_task(self, task: Task) -> bool:
        if self.runner.busy:
            messagebox.showinfo("Tarea en curso", f"Ya se está ejecutando: {self.runner.current.label}\n"
                                "Esperá a que termine o cancelala.")
            return False
        log = self.log_for(task)
        if log is not None:
            log.append(f"> {task.label}")
        self.runner.start(task)
        self.set_status(task.label, "running")
        self.progress.pack(side="right", padx=8)
        self.progress.start(12)
        self.cancel_button.pack(side="right")
        self.root.after(100, self.poll)
        return True

    def poll(self) -> None:
        for kind, task, value in self.runner.poll():
            log = self.log_for(task)
            if kind == "line":
                if log is not None:
                    log.append(str(value))
                continue
            self.progress.stop()
            self.progress.pack_forget()
            self.cancel_button.pack_forget()
            if kind == "error":
                if log is not None:
                    log.append(f"Error al iniciar: {value}", "error")
                self.set_status("No se pudo iniciar la tarea", "error")
                continue
            code = int(value)
            if code == 0:
                self.set_status(f"Listo: {task.label.rstrip('…')}", "success")
                if log is not None:
                    log.append("Listo.", "success")
            else:
                self.set_status(f"Terminó con error ({code}): {task.label.rstrip('…')}", "error")
                if log is not None:
                    log.append(f"Terminó con código {code}.", "error")
            if task.on_done is not None:
                try:
                    task.on_done(code)
                except Exception as exc:  # noqa: BLE001 - keep the GUI alive
                    if log is not None:
                        log.append(f"No se pudieron mostrar los resultados: {exc}", "error")
        if self.runner.busy:
            self.root.after(100, self.poll)

    def cancel_task(self) -> None:
        if self.runner.busy:
            self.runner.cancel()
            self.set_status("Cancelando…", "running")

    def close(self) -> None:
        if self.runner.busy:
            if not messagebox.askyesno("Tarea en curso", "¿Cerrar y detener la tarea en curso?"):
                return
            self.runner.cancel()
        lab = self.modes.get("lab")
        if lab is not None:
            lab.close()
        self.root.destroy()


def main() -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ITBA.PSIB.LiverTumorGUI")
        except Exception:  # noqa: BLE001
            pass
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
