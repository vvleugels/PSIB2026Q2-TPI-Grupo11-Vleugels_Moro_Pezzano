"""Pure helpers of the GUI (no Tk): form fields, config <-> form, presets, run plans, tool commands.

Everything here is testable without a display. The Tk modules only render these definitions.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import copy
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
import shutil
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
FINAL_CONFIG = ROOT / "config.yaml"
LAB_CONFIG = ROOT / "config" / "explore" / "lab.yaml"
PRESETS_DIR = ROOT / "config" / "explore" / "presets"
PROFILE_DIR = ROOT / ".psib_gui"


# ---------------------------------------------------------------------------------------
# Generic mapping helpers
# ---------------------------------------------------------------------------------------
def deep_merge(base: Mapping, override: Mapping) -> dict:
    """Recursive merge (override wins, nested mappings merged key by key)."""
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def get_path(mapping: Mapping, path: tuple[str, ...], default: Any = None) -> Any:
    current: Any = mapping
    for key in path:
        if not isinstance(current, Mapping) or key not in current:
            return default
        current = current[key]
    return current


def set_path(mapping: dict, path: tuple[str, ...], value: Any) -> None:
    current = mapping
    for key in path[:-1]:
        if not isinstance(current.get(key), dict):
            current[key] = {}
        current = current[key]
    current[path[-1]] = value


def clean_config(cfg: Mapping) -> dict:
    """Drop the runtime keys added by load_config (``_root``, ``_output_dir``)."""
    return {key: copy.deepcopy(value) for key, value in cfg.items() if not str(key).startswith("_")}


# ---------------------------------------------------------------------------------------
# Form fields
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Field:
    """One editable parameter, stored at ``path`` inside the configuration mapping."""
    path: tuple[str, ...]
    label: str
    kind: str = "float"            # float | int | bool | choice
    default: Any = None
    choices: tuple = ()
    when: Callable[[Mapping[str, Any]], bool] | None = None
    hint: str = ""

    @property
    def key(self) -> str:
        return ".".join(self.path)

    def visible(self, form: Mapping[str, Any]) -> bool:
        return self.when is None or bool(self.when(form))

    def parse(self, raw: Any) -> Any:
        if self.kind == "bool":
            return bool(raw) if not isinstance(raw, str) else raw.strip().lower() in ("1", "true", "sí", "si", "yes")
        text = str(raw).strip().replace(",", ".") if self.kind in ("float", "int") else str(raw)
        try:
            if self.kind == "float":
                return float(text)
            if self.kind == "int":
                number = float(text)
                if not number.is_integer():
                    raise ValueError
                return int(number)
        except ValueError:
            kind = "un número entero" if self.kind == "int" else "un número"
            raise ValueError(f"«{self.label}» debe ser {kind} (valor: {raw!r}).") from None
        if self.kind == "choice" and self.choices and text not in self.choices:
            raise ValueError(f"«{self.label}» debe ser una de: {', '.join(self.choices)}.")
        return text


def _is(key: str, *values: str) -> Callable[[Mapping[str, Any]], bool]:
    return lambda form: str(form.get(key)) in values


def _all(*conditions) -> Callable[[Mapping[str, Any]], bool]:
    return lambda form: all(condition(form) for condition in conditions)


def _truthy(key: str) -> Callable[[Mapping[str, Any]], bool]:
    return lambda form: str(form.get(key)).lower() in ("true", "1")


def _falsy(key: str) -> Callable[[Mapping[str, Any]], bool]:
    return lambda form: not _truthy(key)(form)


DETECTORS = ("hysteresis", "watershed", "local_growth", "local_contour", "local_graphcut", "hybrid_size")
_DET = "detection.method"
_HU_DETECTORS = _is(_DET, "hysteresis", "watershed")
_LOCAL = _is(_DET, "local_growth", "local_contour", "local_graphcut")
_HYBRID = _is(_DET, "hybrid_size")
_DETECTOR_ON = _truthy("detection.enabled")
_THRESHOLD_ON = _falsy("detection.enabled")

LAB_FIELDS: dict[str, list[Field]] = {
    "hu": [],
    "window": [
        Field(("preprocessing", "hu_window", "enabled"), "Aplicar ventana HU", "bool", True),
        Field(("preprocessing", "hu_window", "center"), "Centro (HU)", "float", 30,
              when=_truthy("preprocessing.hu_window.enabled")),
        Field(("preprocessing", "hu_window", "width"), "Ancho (HU)", "float", 150,
              when=_truthy("preprocessing.hu_window.enabled")),
    ],
    "denoise": [
        Field(("preprocessing", "denoising", "method"), "Filtro", "choice", "gaussian",
              ("none", "gaussian", "bilateral", "mean", "median")),
        Field(("preprocessing", "denoising", "gaussian_sigma"), "σ gaussiano (px)", "float", 1.0,
              when=_is("preprocessing.denoising.method", "gaussian")),
        Field(("preprocessing", "denoising", "bilateral_sigma_color"), "σ color bilateral", "float", 0.08,
              when=_is("preprocessing.denoising.method", "bilateral")),
        Field(("preprocessing", "denoising", "bilateral_sigma_spatial"), "σ espacial bilateral (px)", "float", 3.0,
              when=_is("preprocessing.denoising.method", "bilateral")),
        Field(("preprocessing", "denoising", "mean_size"), "Tamaño de la media (impar)", "int", 3,
              when=_is("preprocessing.denoising.method", "mean")),
        Field(("preprocessing", "denoising", "median_size"), "Tamaño de la mediana (impar)", "int", 3,
              when=_is("preprocessing.denoising.method", "median")),
    ],
    "enhance": [
        Field(("preprocessing", "enhancement", "method"), "Ecualización", "choice", "none",
              ("none", "histogram_equalization", "clahe")),
        Field(("preprocessing", "enhancement", "clahe_clip_limit"), "Límite CLAHE (0–1)", "float", 0.1,
              when=_is("preprocessing.enhancement.method", "clahe")),
        Field(("preprocessing", "enhancement", "clahe_kernel_size"), "Ventana CLAHE (px)", "int", 5,
              when=_is("preprocessing.enhancement.method", "clahe")),
        Field(("preprocessing", "enhancement", "contrast"), "Contraste (1 = neutro)", "float", 1.0),
    ],
    "edges": [
        Field(("edge_analysis", "operator"), "Operador", "choice", "none", ("none", "sobel", "prewitt", "laplace"),
              hint="Sobel y Prewitt se muestran para inspección; solo Laplace modifica la imagen umbralizada "
                   "(realce laplaciano)."),
        Field(("edge_analysis", "sharpen_alpha"), "α del realce laplaciano", "float", 0.5,
              when=_is("edge_analysis.operator", "laplace")),
    ],
    "threshold": [
        Field(("detection", "enabled"), "Usar un detector experimental", "bool", False),
        Field(("segmentation", "method"), "Método de umbral", "choice", "otsu", ("global", "otsu", "statistical"),
              when=_THRESHOLD_ON),
        Field(("segmentation", "threshold"), "Umbral manual [0–1]", "float", 0.45,
              when=_all(_THRESHOLD_ON, _is("segmentation.method", "global"))),
        Field(("segmentation", "k"), "k (media ± k·desvío)", "float", 1.0,
              when=_all(_THRESHOLD_ON, _is("segmentation.method", "statistical"))),
        Field(("segmentation", "direction"), "Dirección", "choice", "lower", ("lower", "upper"),
              when=_all(_THRESHOLD_ON, _is("segmentation.method", "statistical"))),
        Field(("detection", "method"), "Detector", "choice", "hysteresis", DETECTORS, when=_DETECTOR_ON),
        Field(("detection", "sigma_mm"), "Suavizado (mm)", "float", 0.6, when=_all(_DETECTOR_ON, _HU_DETECTORS)),
        Field(("detection", "high"), "Umbral de semillas (high)", "float", 1.0, when=_DETECTOR_ON),
        Field(("detection", "low"), "Umbral de crecimiento (low)", "float", 0.33,
              when=_all(_DETECTOR_ON, lambda f: _HU_DETECTORS(f) or _HYBRID(f))),
        Field(("detection", "min_area_mm2"), "Área mínima del detector (mm²)", "float", 1.0,
              when=_all(_DETECTOR_ON, _HU_DETECTORS)),
        Field(("detection", "background_sigma_mm"), "σ de fondo (mm)", "float", 10.0,
              when=_all(_DETECTOR_ON, _HU_DETECTORS)),
        Field(("detection", "noise_floor_hu"), "Piso de ruido (HU)", "float", 5.0,
              when=_all(_DETECTOR_ON, _HU_DETECTORS)),
        Field(("detection", "refinement"), "Tolerancia / peso de refinamiento", "float", 2.0,
              when=_all(_DETECTOR_ON, _LOCAL)),
        Field(("detection", "polarity"), "Candidatos", "choice", "dark", ("dark", "both"),
              when=_all(_DETECTOR_ON, _LOCAL)),
        Field(("detection", "context"), "Usar cortes vecinos", "bool", True, when=_all(_DETECTOR_ON, _LOCAL)),
        Field(("local_pipeline",), "Imagen de entrada", "choice", "configured", ("configured", "raw_hu"),
              when=_all(_DETECTOR_ON, _LOCAL),
              hint="configured: ventana + suavizado + realce de este laboratorio; raw_hu: HU originales."),
        Field(("detection", "max_diameter_mm"), "Diámetro máx. agregado (mm)", "float", 10.0,
              when=_all(_DETECTOR_ON, _HYBRID)),
        Field(("detection", "addition_rule"), "Regla de agregado", "choice", "disjoint", ("disjoint", "complete"),
              when=_all(_DETECTOR_ON, _HYBRID)),
    ],
    "morphology": [
        Field(("segmentation", "opening"), "Apertura", "bool", True),
        Field(("segmentation", "closing"), "Cierre", "bool", True),
        Field(("segmentation", "fill_holes"), "Rellenar huecos", "bool", True),
        Field(("segmentation", "footprint"), "Elemento estructurante", "choice", "disk", ("disk", "square")),
        Field(("segmentation", "radius"), "Radio (px)", "int", 2),
        Field(("segmentation", "min_area"), "Área mínima (px)", "int", 50),
    ],
    "result": [],
}
LAB_FIELDS["detector"] = LAB_FIELDS["threshold"]
ALL_LAB_FIELDS = [f for key in ("window", "denoise", "enhance", "edges", "threshold", "morphology")
                  for f in LAB_FIELDS[key]]
_DETECTION_FORM_KEYS = {f.path[1] for f in ALL_LAB_FIELDS if f.path[0] == "detection"}

STAGE_HELP = {
    "hu": "Corte original en unidades Hounsfield. Pasá el mouse para leer el valor de cada píxel.",
    "window": "Recorta las HU a [centro − ancho/2, centro + ancho/2] y escala a [0, 1] dentro del hígado.",
    "denoise": "Suavizado dentro de la máscara hepática para reducir el ruido antes de umbralizar.",
    "enhance": "Ecualización opcional del histograma (global o CLAHE) y ajuste de contraste.",
    "edges": "Operador de bordes aplicado a la imagen realzada.",
    "threshold": "Umbral dentro del hígado (o un detector experimental). En rojo, la máscara cruda.",
    "detector": "Salida del detector experimental: mapa de puntaje y candidatos.",
    "morphology": "Apertura, cierre, relleno de huecos y área mínima sobre la máscara cruda.",
    "result": "Predicción final (naranja) contra la referencia (celeste), con Dice e IoU del corte.",
}


def config_to_form(cfg: Mapping, fields: list[Field] = ALL_LAB_FIELDS) -> dict[str, Any]:
    """Form values (bools as bool, the rest as text) read from a configuration mapping."""
    values: dict[str, Any] = {}
    for item in fields:
        value = get_path(cfg, item.path, item.default)
        if item.kind == "bool":
            values[item.key] = bool(value) if not isinstance(value, str) else value.lower() in ("true", "1")
        elif item.key == "local_pipeline" and value not in item.choices:
            values[item.key] = item.default
        else:
            values[item.key] = "" if value is None else str(value)
    return values


def form_to_config(base: Mapping, form: Mapping[str, Any], fields: list[Field] = ALL_LAB_FIELDS) -> dict:
    """New configuration: ``base`` with every *visible* field of ``form`` written in.

    The ``detection`` section is rebuilt from the visible fields of the chosen detector, so keys
    of another detector never leak into it (each detector validates its own keys). Keys of the
    base detector that the form does not edit are kept when the detector method is unchanged
    (for example the extra parameters of a YAML preset).
    """
    cfg = copy.deepcopy(dict(base))
    for item in fields:
        if item.visible(form) and item.path[0] != "detection":
            set_path(cfg, item.path, item.parse(form.get(item.key, item.default)))
    enabled = Field(("detection", "enabled"), "detector", "bool").parse(form.get("detection.enabled", False))
    if not enabled:
        cfg["detection"] = {**{k: v for k, v in dict(cfg.get("detection", {})).items()}, "enabled": False}
        return cfg
    method = Field(("detection", "method"), "Detector", "choice", choices=DETECTORS).parse(
        form.get("detection.method", "hysteresis"))
    previous = dict(base.get("detection", {}))
    detection: dict[str, Any] = {}
    if previous.get("method") == method:
        detection.update({k: v for k, v in previous.items() if k not in _DETECTION_FORM_KEYS})
    detection.update(enabled=True, method=method)
    for item in fields:
        if item.path[0] == "detection" and item.visible(form) and item.path[1] not in ("enabled", "method"):
            detection[item.path[1]] = item.parse(form.get(item.key, item.default))
    if method == "hybrid_size":
        high, low = detection.pop("high", 1.5), detection.pop("low", 0.5)
        detection["hu_settings"] = {"method": "watershed", "high": high, "low": low, "min_area_mm2": 0.0}
        detection["base_config"] = {"preprocessing": copy.deepcopy(cfg.get("preprocessing", {})),
                                    "segmentation": copy.deepcopy(cfg.get("segmentation", {}))}
    cfg["detection"] = detection
    return cfg


def config_differences(a: Mapping, b: Mapping, fields: list[Field] = ALL_LAB_FIELDS) -> list[str]:
    """Human-readable list of the form parameters that differ between two configurations."""
    form_a, form_b = config_to_form(a, fields), config_to_form(b, fields)
    lines = []
    for item in fields:
        if (item.visible(form_a) or item.visible(form_b)) and form_a[item.key] != form_b[item.key]:
            lines.append(f"{item.label}: {form_a[item.key]} → {form_b[item.key]}")
    return lines


# ---------------------------------------------------------------------------------------
# Presets of the lab
# ---------------------------------------------------------------------------------------
FINAL_PRESET = "Método final (config.yaml)"


def list_presets(presets_dir: Path = PRESETS_DIR) -> list[str]:
    names = [FINAL_PRESET]
    controls = presets_dir / "controls.json"
    if controls.is_file():
        names += [name for name in json.loads(controls.read_text(encoding="utf-8")) if name != "default"]
        names.append("default (histórico)")
    names += sorted(path.stem for path in presets_dir.glob("*.yaml"))
    return names


def merge_preset(controls: Mapping, name: str) -> dict:
    """A controls.json preset: the historical ``default`` block overridden by the preset,
    every key copied as is (no field is forced from another method)."""
    preset = deep_merge(controls["default"], controls[name]) if name != "default" else copy.deepcopy(controls["default"])
    preset.get("preprocessing", {}).pop("crop_margin", None)
    return preset


def apply_preset(cfg: Mapping, name: str, presets_dir: Path = PRESETS_DIR,
                 final_cfg: Mapping | None = None) -> dict:
    """Configuration ``cfg`` with preset ``name`` applied (see :func:`list_presets`)."""
    if name == FINAL_PRESET:
        final = final_cfg if final_cfg is not None else yaml.safe_load(FINAL_CONFIG.read_text(encoding="utf-8"))
        result = deep_merge(cfg, {key: final[key] for key in ("preprocessing", "segmentation") if key in final})
        result["detection"] = {**dict(result.get("detection", {})), "enabled": False}
        result["classification"] = {"method": "otsu"}
        result["edge_analysis"] = {**dict(result.get("edge_analysis", {})), "operator": "none"}
        return result
    if name.startswith("default"):
        name = "default"
    path = presets_dir / f"{name}.yaml"
    if path.is_file():
        preset = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    else:
        controls = json.loads((presets_dir / "controls.json").read_text(encoding="utf-8"))
        if name not in controls:
            raise ValueError(f"No existe el preset {name!r}.")
        preset = merge_preset(controls, name)
    result = deep_merge(cfg, {k: v for k, v in preset.items() if k != "detection"})
    if "detection" in preset:
        result["detection"] = copy.deepcopy(preset["detection"])
    return result


# ---------------------------------------------------------------------------------------
# Final mode: method card, run plan and the config handed to the scripts
# ---------------------------------------------------------------------------------------
def method_summary(cfg: Mapping) -> tuple[list[str], list[str]]:
    """(lines describing the final method, warnings) for the read-only Método step."""
    prep = cfg.get("preprocessing", {})
    window = prep.get("hu_window", {})
    denoise = prep.get("denoising", {})
    enhancement = prep.get("enhancement", {})
    seg = cfg.get("segmentation", {})
    lines = []
    lines.append(f"Ventana HU: centro {window.get('center')} · ancho {window.get('width')}"
                 if window.get("enabled", True) else "Ventana HU: no (rango del hígado)")
    method = str(denoise.get("method", "gaussian"))
    detail = {"gaussian": f"σ = {denoise.get('gaussian_sigma', 0.6)} px",
              "bilateral": f"σ color {denoise.get('bilateral_sigma_color', 0.08)} · σ espacial "
                           f"{denoise.get('bilateral_sigma_spatial', 3.0)}",
              "mean": f"tamaño {denoise.get('mean_size', 3)}", "median": f"tamaño {denoise.get('median_size', 3)}",
              }.get(method, "")
    lines.append(f"Suavizado: {method}" + (f" ({detail})" if detail else ""))
    eq = str(enhancement.get("method", "none"))
    if eq != "none" or float(enhancement.get("contrast", 1.0)) != 1.0:
        lines.append(f"Realce: {eq} · contraste {enhancement.get('contrast', 1.0)}")
    else:
        lines.append("Realce: ninguno")
    seg_method = seg.get("method", "global")
    threshold = {"otsu": "Otsu (clase más oscura dentro del hígado)",
                 "global": f"global, umbral {seg.get('threshold', 0.45)}",
                 "statistical": f"estadístico, media {'+' if seg.get('direction') == 'upper' else '−'} "
                                f"{seg.get('k', 1.0)}·desvío"}.get(seg_method, seg_method)
    lines.append(f"Umbral: {threshold}")
    steps = [name for key, name in (("opening", "apertura"), ("closing", "cierre"), ("fill_holes", "relleno de huecos"))
             if seg.get(key)]
    lines.append(f"Morfología: {', '.join(steps) or 'ninguna'} · {seg.get('footprint', 'disk')} r = {seg.get('radius', 2)}")
    lines.append(f"Área mínima: {seg.get('min_area', 10)} px · todo dentro del hígado de referencia")
    warnings = []
    classification = cfg.get("classification", {})
    if classification.get("method", "otsu") != "otsu":
        label = {"glcm": "Otsu + regresión logística con GLCM",
                 "glcm_wavelets": "Otsu + regresión logística con GLCM y wavelets"}.get(
                     classification.get("method"), classification.get("method"))
        lines.append(f"Clasificación: {label}")
        if not classification.get("model_path") or not Path(classification["model_path"]).is_file():
            warnings.append("Falta el modelo entrenado de clasificación.")
    detection = cfg.get("detection", {})
    if detection.get("enabled"):
        warnings.append(f"Esta configuración activa un detector experimental ({detection.get('method')}). "
                        "El flujo final no lo acepta: usalo desde el Laboratorio.")
    if str(cfg.get("edge_analysis", {}).get("operator", "none")).lower() != "none":
        warnings.append("La configuración define un operador de bordes; el flujo final no lo usa.")
    return lines, warnings


def run_plan_lines(cfg: Mapping, n_cases: int, slices: int, seed: int, case_ids: list[int],
                   config_name: str, whole: bool = False, available: int | None = None) -> list[str]:
    if whole:
        lines = [f"• Toda la base: {available if available is not None else 'todos los'} casos, "
                 "todos los cortes con hígado (sin selección; sin figuras por corte)"]
    else:
        cases = (f"{len(case_ids)} casos marcados ({', '.join(f'{c:03d}' for c in case_ids[:8])}"
                 f"{'…' if len(case_ids) > 8 else ''})" if case_ids
                 else f"{n_cases} casos al azar (semilla {seed})")
        lines = [f"• {cases} · {slices} cortes por caso"]
    method, _ = method_summary(cfg)
    lines += [f"• {line}" for line in method]
    lines.append(f"• Configuración: {config_name}")
    lines.append("• Salida: results/segmentation/<fecha-hora>/")
    return lines


def validate_selection(n_cases: Any, slices: Any, seed: Any, available: int | None = None) -> tuple[int, int, int]:
    try:
        n_cases, slices, seed = int(n_cases), int(slices), int(seed)
    except (TypeError, ValueError):
        raise ValueError("Casos, cortes por caso y semilla deben ser números enteros.") from None
    if n_cases < 1 or (available is not None and n_cases > available):
        raise ValueError(f"La cantidad de casos debe estar entre 1 y {available or '∞'}.")
    if not 3 <= slices <= 5:
        raise ValueError("Los cortes por caso deben estar entre 3 y 5.")
    if seed < 0:
        raise ValueError("La semilla debe ser un entero no negativo.")
    return n_cases, slices, seed


def base_config_file(path: Path) -> Path:
    """The file load_config would actually read (a sibling config.local.yaml wins)."""
    path = Path(path).expanduser().resolve()
    local = path.with_name("config.local.yaml")
    return local if local.is_file() else path


def write_run_config(source: Path, out_path: Path, overrides: Mapping | None = None) -> Path:
    """Small YAML that ``extends`` ``source`` and overrides only ``overrides`` (e.g. selection)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    document = {"extends": str(base_config_file(source))}
    document.update(copy.deepcopy(dict(overrides or {})))
    out_path.write_text("# Generado por la interfaz; no editar a mano.\n"
                        + yaml.safe_dump(document, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_path


def selection_overrides(n_cases: int, slices: int, seed: int, case_ids: list[int], whole: bool = False) -> dict:
    """``whole=True``: no selection, every case and every liver slice (``selection.scope: all``)."""
    if whole:
        return {"selection": {"scope": "all"}}
    selection = {"scope": "sample", "n_cases": len(case_ids) if case_ids else n_cases, "slices_per_case": slices,
                 "seed": seed, "case_ids": list(case_ids) if case_ids else None}
    return {"selection": selection}


def save_lab_config(cfg: Mapping, path: Path, final_config: Path = FINAL_CONFIG) -> Path:
    """Save what was tested in the lab as a new YAML that extends the final config.

    Only the method sections are written; data and output folders keep coming from
    ``config.yaml``. A trained classifier is copied to ``<name>.model.json``. The final flow never changes unless this file is chosen in its Método step.
    """
    path = Path(path)
    try:
        parent = os.path.relpath(final_config, path.parent).replace(os.sep, "/")
    except ValueError:  # different drive on Windows
        parent = str(final_config)
    sections = {key: copy.deepcopy(cfg[key]) for key in
                ("preprocessing", "segmentation", "edge_analysis", "detection", "local_pipeline", "classification") if key in cfg}
    path.parent.mkdir(parents=True, exist_ok=True)
    classification = sections.get("classification", {})
    if classification.get("method", "otsu") == "otsu":
        classification.pop("model_path", None)
    elif classification.get("model_path"):
        # Keep the trained model beside the YAML, with a relative path: both can be shared.
        source, model = Path(classification["model_path"]), path.with_suffix(".model.json")
        if source.resolve() != model.resolve():
            shutil.copyfile(source, model)
        classification["model_path"] = model.name
    document = {"extends": parent, **sections}
    header = (f"# Configuración guardada desde el Laboratorio ({datetime.now():%Y-%m-%d %H:%M}).\n"
              "# Para usarla en el flujo final, elegila en el paso «Método».\n")
    path.write_text(header + yaml.safe_dump(document, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------------------
# Lab tools: every exploratory script, with its arguments
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolArg:
    flag: str                     # "--run-id", or "" for a positional argument
    label: str
    kind: str = "text"            # text | int | float | bool | path | choice | list
    default: Any = ""
    choices: tuple = ()
    required: bool = False


@dataclass(frozen=True)
class ToolSpec:
    key: str
    title: str
    script: str
    description: str
    args: tuple[ToolArg, ...] = ()
    uses_config: bool = True
    output: str = ""              # results subfolder, for "Abrir resultados"
    group: str = "Laboratorio"


def _run_id(prefix: str) -> ToolArg:
    return ToolArg("--run-id", "ID de la corrida", "text", f"{prefix}-{{now}}", required=True)


TOOLS: tuple[ToolSpec, ...] = (
    ToolSpec("lab2d", "Corrida 2D con la configuración actual", "explore/run_segmentation_lab.py",
             "Segmenta los cortes de la selección actual con los parámetros del laboratorio (umbral o detector). "
             "Con «barrido», prueba la grilla de umbrales/morfologías y elige la mejor.",
             (_run_id("lab"), ToolArg("--sweep", "Barrido de parámetros", "bool", False)), output="segmentation"),
    ToolSpec("detection", "Detectores: barrido y benchmark", "explore/run_detection.py",
             "Evalúa los detectores por histéresis / watershed sobre la selección (barrido de 48 configuraciones).",
             (_run_id("det"), ToolArg("--sweep", "Barrido", "bool", True),
              ToolArg("--benchmark", "Medir tiempos", "bool", False),
              ToolArg("--historical-run", "Corrida histórica (opcional)", "path")), output="segmentation"),
    ToolSpec("local", "Segmentación local (crecimiento / contorno / graph cut)", "explore/run_local_segmentation.py",
             "Corre el detector local configurado sobre la selección.", (_run_id("local"),), output="segmentation"),
    ToolSpec("filters", "Comparar filtros", "explore/compare_filters.py",
             "Compara suavizados y realces sobre los cortes seleccionados (figuras y tabla).", output="figures"),
    ToolSpec("methods", "Comparar métodos (Wilcoxon + Holm)", "explore/compare_methods.py",
             "Prueba pareada entre dos configuraciones de una corrida con barrido.",
             (ToolArg("--run-id", "Corrida 2D", "text", required=True),
              ToolArg("--compare", "Par a comparar (A,B)", "text", "cfg_000,cfg_001", required=True)),
             output="segmentation"),
    ToolSpec("lesions", "Evaluación por lesión", "explore/evaluate_lesions.py",
             "Empareja lesiones predichas y de referencia (IoU) en una corrida 2D.",
             (ToolArg("--run-id", "Corrida 2D", "text", required=True),
              ToolArg("--configuration-id", "Configuración", "text", "best"),
              ToolArg("--min-iou", "IoU mínimo (opcional)", "float"),
              ToolArg("--output-name", "Carpeta de salida", "text", "lesion_eval")), output="segmentation"),
    ToolSpec("agreement", "Concordancia de áreas (Bland–Altman)", "explore/analyze_agreement.py",
             "Bland–Altman y correlación a partir de un lesion_matches.csv.",
             (ToolArg("--lesion-matches", "Archivo lesion_matches.csv", "path", required=True),
              ToolArg("--output-dir", "Carpeta de salida (opcional)", "path")), uses_config=False),
    ToolSpec("features", "Gráficos de texturas", "explore/plot_features.py",
             "Grafica las texturas GLCM extraídas (requiere correr «Texturas» en el flujo final).", output="figures"),
    ToolSpec("dataset", "Explorar el dataset", "explore/explore_dataset.py",
             "Inventario de volúmenes, espaciados y tamaños tumorales (usa config.yaml).", uses_config=False),
    ToolSpec("cases", "Inventario para elegir casos", "explore/select_cases.py",
             "Arma el pool de casos candidatos (usa config.yaml).", uses_config=False),
    ToolSpec("preprocess", "Preprocesar la selección", "explore/preprocess_selected.py",
             "Guarda las imágenes preprocesadas de los cortes seleccionados (usa config.yaml).", uses_config=False),
    ToolSpec("detector_tasks", "Detector en compresión / reconstrucción / 3D", "explore/run_with_detector.py",
             "Corre los análisis del flujo final con el detector experimental de esta configuración.",
             (ToolArg("", "Análisis", "choice", "compression", ("compression", "reconstruction", "morphology3d")),
              ToolArg("--run-id", "ID (3D: corrida 2D del laboratorio)", "text"),
              ToolArg("--configuration-id", "Configuración (3D)", "text", "best"),
              ToolArg("--cases", "Casos (3D, separados por espacio)", "list"),
              ToolArg("--workers", "Procesos en paralelo (3D)", "int"))),
    ToolSpec("strip", "Guardar la tira de etapas como PNG", "explore/stages_cli.py",
             "Exporta las etapas de un corte (como la tira de esta pantalla) a results/figures.",
             (ToolArg("--case", "Caso", "int", required=True), ToolArg("--slice", "Corte (índice base 0)", "int", required=True),
              ToolArg("--output", "Archivo de salida (opcional)", "path")), output="figures"),
)


def tool_defaults(spec: ToolSpec, now: datetime | None = None) -> dict[str, Any]:
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return {arg.label: (arg.default.replace("{now}", stamp) if isinstance(arg.default, str) else arg.default)
            for arg in spec.args}


def build_tool_command(spec: ToolSpec, values: Mapping[str, Any], config_path: Path | None,
                       python: str = "python") -> list[str]:
    """Command line for one tool; raises ValueError for missing or invalid values."""
    command = [python, str(ROOT / "scripts" / spec.script)]
    positional, options = [], []
    for arg in spec.args:
        raw = values.get(arg.label, arg.default)
        if arg.kind == "bool":
            if bool(raw):
                options.append(arg.flag)
            continue
        text = "" if raw is None else str(raw).strip()
        if not text:
            if arg.required:
                raise ValueError(f"Falta «{arg.label}».")
            continue
        if arg.kind in ("int", "float"):
            Field((arg.label,), arg.label, arg.kind).parse(text)
        if arg.kind == "choice" and arg.choices and text not in arg.choices:
            raise ValueError(f"«{arg.label}» debe ser una de: {', '.join(arg.choices)}.")
        items = text.replace(",", " ").split() if arg.kind == "list" else [text]
        if arg.kind == "list":
            for item in items:
                Field((arg.label,), arg.label, "int").parse(item)
        if arg.flag:
            options += [arg.flag, *items]
        else:
            positional += items
    if spec.uses_config:
        if config_path is None:
            raise ValueError("Esta herramienta necesita una configuración.")
        options += ["--config", str(config_path)]
    return command + positional + options
