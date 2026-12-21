"""Project configuration loading and path resolution."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PATH_KEYS = ("data_dir", "output_dir")


def _merge(base: dict, override: dict) -> dict:
    """Recursive dict merge: ``override`` wins; nested mappings are merged key by key."""
    merged = dict(base)
    for key, value in override.items():
        merged[key] = _merge(merged[key], value) if isinstance(value, dict) and isinstance(merged.get(key), dict) else value
    return merged


def _load_raw(path: Path, seen: tuple = ()) -> dict[str, Any]:
    """Read one YAML file, following ``extends: <other.yaml>`` (relative to this file).

    Path keys are made absolute relative to the file that defines them, so a lab
    config can inherit ``data_dir``/``output_dir`` from the main ``config.yaml``.
    """
    if path in seen:
        raise ValueError(f"Configuration 'extends' cycle at {path}")
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML mapping: {path}")
    for key in PATH_KEYS:
        if key in config:
            value = Path(config[key]).expanduser()
            config[key] = str((value if value.is_absolute() else path.parent / value).resolve())
    classification = config.get("classification")
    if isinstance(classification, dict) and classification.get("model_path"):
        value = Path(classification["model_path"]).expanduser()
        classification["model_path"] = str((value if value.is_absolute() else path.parent / value).resolve())
    parent = config.pop("extends", None)
    if parent:
        base = _load_raw((path.parent / parent).resolve(), seen + (path,))
        config = _merge(base, config)
    return config


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML config, preferring a sibling ``config.local.yaml``.

    A config may start with ``extends: ../../config.yaml`` to inherit everything
    from another file and override only some keys (the lab configs do this).
    Relative data/output/model paths are resolved against the file that defines them.
    The returned mapping includes ``_root`` and ``_output_dir`` absolute paths.
    """
    config_path = Path(path).expanduser().resolve() if path else Path(__file__).resolve().parents[3] / "config.yaml"
    local_path = config_path.with_name("config.local.yaml")
    selected_path = local_path if local_path.is_file() else config_path
    config = _load_raw(selected_path)
    root = selected_path.parent
    for key, default in (("data_dir", "data"), ("output_dir", "results")):
        value = Path(config.get(key, default)).expanduser()
        config[key] = str((value if value.is_absolute() else root / value).resolve())
    output = Path(config["output_dir"])
    (output / "figures").mkdir(parents=True, exist_ok=True)
    config["_root"] = root
    config["_output_dir"] = output
    return config
