"""Interactive 3D view of one case: reference and (optionally) the method's prediction.

``case_meshes`` does the heavy work (reading the volume, segmenting every slice, building
simplified meshes) without Tk, so it runs in a background thread. ``Surface3DWindow`` shows
the result in a matplotlib figure embedded in Tk: drag to rotate, wheel/toolbar to zoom.
"""
from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import ttk

import numpy as np

REFERENCE_COLOR = "#2E9E5B"
PREDICTION_COLOR = "#E8743B"
MAX_FACES = 15000            # per surface: keeps rotation fluid in matplotlib


@dataclass
class CaseMeshes:
    case_id: int
    spacing: tuple
    reference: tuple[np.ndarray, np.ndarray]
    prediction: tuple[np.ndarray, np.ndarray] | None = None
    bounds: tuple[np.ndarray, np.ndarray] | None = None     # (min_mm, max_mm) of everything drawn
    info: dict = field(default_factory=dict)


def _liver_box(liver_xy: np.ndarray, liver_z: np.ndarray, shape):
    if not liver_z.any():
        return (0, 0, 0), tuple(slice(0, n) for n in shape)
    rows, cols, zs = (np.flatnonzero(liver_xy.any(axis=1)), np.flatnonzero(liver_xy.any(axis=0)),
                      np.flatnonzero(liver_z))
    origin = (int(rows[0]), int(cols[0]), int(zs[0]))
    return origin, (slice(origin[0], int(rows[-1]) + 1), slice(origin[1], int(cols[-1]) + 1),
                    slice(origin[2], int(zs[-1]) + 1))


def case_meshes(case_id: int, data_dir: Path, run_dir: Path | None = None, *, min_component_voxels: int = 8,
                max_faces: int = MAX_FACES, progress=None) -> CaseMeshes:
    """Reference tumour surface of a case and, with ``run_dir``, the 3D prediction of that run's
    method (every slice segmented, components < ``min_component_voxels`` removed, as in
    «Segmentar en 3D»)."""
    import yaml
    from psib.core.data_io import case_geometry, iter_case_slices, load_segmentation
    from psib.core.metrics import dice_score
    from psib.core.morphology3d import filter_components_3d
    from psib.core.surface import surface_mesh

    shape, spacing = case_geometry(case_id, data_dir)
    info: dict = {}
    if run_dir is None:
        labels = load_segmentation(case_id, data_dir)
        reference, origin, prediction = labels == 2, (0, 0, 0), None
    else:
        from psib.final.pipeline import predict_slice
        from scripts.final.evaluate_morphology_3d import resolve_configuration
        _, settings = resolve_configuration(run_dir, "cfg_000")
        cfg = yaml.safe_load((run_dir / "effective_config.yaml").read_text(encoding="utf-8"))
        # Only slices with liver can hold tumour or prediction: keep just those (memory stays small).
        slices: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        liver_xy, liver_z = np.zeros(shape[:2], dtype=bool), np.zeros(shape[2], dtype=bool)
        for index, hu, labels, slice_spacing in iter_case_slices(case_id, data_dir=data_dir):
            liver = labels > 0
            if liver.any():
                slices[index] = (labels == 2, predict_slice(hu, liver, cfg, settings, slice_spacing))
                liver_xy |= liver
                liver_z[index] = True
            if progress is not None and index % 25 == 0:
                progress(f"Segmentando el caso {case_id:03d}: corte {index} de {shape[2]}…")
        origin, box = _liver_box(liver_xy, liver_z, shape)
        depth = box[2].stop - box[2].start
        reference = np.zeros((box[0].stop - box[0].start, box[1].stop - box[1].start, depth), dtype=bool)
        raw = np.zeros_like(reference)
        for index, (ref_slice, pred_slice) in slices.items():
            reference[:, :, index - origin[2]] = ref_slice[box[0], box[1]]
            raw[:, :, index - origin[2]] = pred_slice[box[0], box[1]]
        del slices
        prediction = filter_components_3d(raw, spacing, min_component_voxels)
        info["dice"] = dice_score(prediction, reference)
        info["prediction_cm3"] = float(prediction.sum() * np.prod(spacing) / 1000)
    info["reference_cm3"] = float(reference.sum() * np.prod(spacing) / 1000)
    if progress is not None:
        progress("Armando las superficies…")
    ref_mesh = surface_mesh(reference, spacing, max_faces, origin)
    pred_mesh = surface_mesh(prediction, spacing, max_faces, origin) if prediction is not None else None
    info["reference_step"] = ref_mesh[2]
    if pred_mesh is not None:
        info["prediction_step"] = pred_mesh[2]
    points = [mesh[0] for mesh in (ref_mesh, pred_mesh) if mesh is not None and len(mesh[0])]
    bounds = (np.min([p.min(axis=0) for p in points], axis=0), np.max([p.max(axis=0) for p in points], axis=0)) \
        if points else None
    return CaseMeshes(case_id, tuple(spacing), ref_mesh[:2], pred_mesh[:2] if pred_mesh else None, bounds, info)


class Surface3DWindow(tk.Toplevel):
    """Rotatable 3D view (matplotlib in Tk) with toggles for reference and prediction."""

    def __init__(self, parent, meshes: CaseMeshes) -> None:
        super().__init__(parent)
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        from matplotlib.figure import Figure
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        self.title(f"Caso {meshes.case_id:03d} · vista 3D interactiva")
        self.geometry("900x760")
        self.meshes = meshes
        self.figure = Figure(figsize=(8, 6.5), dpi=100)
        self.axes = self.figure.add_subplot(111, projection="3d")
        self.collections: dict[str, Poly3DCollection] = {}
        layers = [("reference", "Referencia", meshes.reference, REFERENCE_COLOR, 0.35)]
        if meshes.prediction is not None:
            layers.append(("prediction", "Predicción del método", meshes.prediction, PREDICTION_COLOR, 0.55))
        for key, _label, (vertices, faces), color, alpha in layers:
            if len(faces):
                collection = Poly3DCollection(vertices[faces], facecolor=color, edgecolor="none", alpha=alpha)
                self.axes.add_collection3d(collection)
                self.collections[key] = collection
        if meshes.bounds is not None:
            low, high = meshes.bounds
            self.axes.set_xlim(low[0], high[0])
            self.axes.set_ylim(low[1], high[1])
            self.axes.set_zlim(low[2], high[2])
            self.axes.set_box_aspect(np.maximum(high - low, 1))
        else:
            self.axes.text2D(0.5, 0.5, "No hay tumor en la referencia ni en la predicción.",
                             transform=self.axes.transAxes, ha="center")
        self.axes.set_xlabel("X (mm)")
        self.axes.set_ylabel("Y (mm)")
        self.axes.set_zlabel("Z (mm)")
        self.axes.set_title(self.summary(), fontsize=10)

        controls = ttk.Frame(self, padding=(8, 6))
        controls.pack(fill="x")
        self.visible: dict[str, tk.BooleanVar] = {}
        for key, label, _mesh, color, _alpha in layers:
            var = tk.BooleanVar(value=True)
            self.visible[key] = var
            swatch = tk.Label(controls, text="  ", background=color)
            swatch.pack(side="left", padx=(8, 3))
            ttk.Checkbutton(controls, text=label, variable=var, command=self.redraw).pack(side="left")
        for text, (elevation, azimuth) in (("Axial", (90, -90)), ("Coronal", (0, -90)), ("Sagital", (0, 0)),
                                           ("Oblicua", (25, -60))):
            ttk.Button(controls, text=text, width=8,
                       command=lambda e=elevation, a=azimuth: self.view(e, a)).pack(side="right", padx=2)
        ttk.Label(controls, text="Vista:").pack(side="right", padx=(12, 4))
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        NavigationToolbar2Tk(self.canvas, self).update()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        ttk.Label(self, text="Arrastrá con el botón izquierdo para girar y con el derecho para acercar. "
                  "La malla está simplificada para que gire fluido.", padding=(8, 2)).pack(fill="x")
        self.view(25, -60)
        self.protocol("WM_DELETE_WINDOW", self.close)

    def summary(self) -> str:
        info = self.meshes.info
        text = f"Caso {self.meshes.case_id:03d} · referencia {info.get('reference_cm3', 0):.1f} cm³"
        if "dice" in info:
            text += f" · predicción {info['prediction_cm3']:.1f} cm³ · Dice 3D {info['dice']:.3f}"
        return text

    def view(self, elevation: float, azimuth: float) -> None:
        self.axes.view_init(elev=elevation, azim=azimuth)
        self.canvas.draw_idle()

    def redraw(self) -> None:
        for key, collection in self.collections.items():
            collection.set_visible(self.visible[key].get())
        self.canvas.draw_idle()

    def close(self) -> None:
        self.figure.clear()
        self.destroy()
