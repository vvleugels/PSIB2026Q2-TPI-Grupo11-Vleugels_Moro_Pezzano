"""Pure image helpers of the GUI: stage images to RGB, overlays, crops (no Tk)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

PREDICTION = (255, 150, 40)
REFERENCE = (60, 190, 255)
RAW_MASK = (255, 70, 70)
CANDIDATES = (190, 90, 255)
LIVER = (255, 221, 80)
DISPLAY_HU = (-160.0, 240.0)   # display window for the raw HU stage


def scale_unit(image: np.ndarray, mask: np.ndarray | None = None, robust: bool = False) -> np.ndarray:
    """Scale to [0, 1]; ``robust`` uses the 1st/99th percentiles (for edge responses)."""
    image = np.asarray(image, dtype=np.float32)
    values = image[mask] if mask is not None and mask.any() else image.ravel()
    if values.size == 0:
        return np.zeros_like(image)
    low, high = (np.percentile(values, (1, 99)) if robust else (values.min(), values.max()))
    if high <= low:
        return np.zeros_like(image)
    return np.clip((image - low) / (high - low), 0, 1)


def gray_for_stage(key: str, image: np.ndarray | None, liver: np.ndarray, info: dict | None = None) -> np.ndarray:
    """Grayscale [0, 1] image shown for one stage."""
    if image is None:
        return np.zeros(liver.shape, dtype=np.float32)
    if key in ("hu", "result", "classification"):
        low, high = DISPLAY_HU
        return np.clip((np.asarray(image, np.float32) - low) / (high - low), 0, 1)
    if key == "edges" and not (info or {}).get("skipped", False):
        return scale_unit(image, liver, robust=True)
    if key == "detector":
        return scale_unit(image, liver, robust=True)
    return np.clip(np.asarray(image, dtype=np.float32), 0, 1)


def boundary(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    return mask & ~ndimage.binary_erosion(mask)


def compose(gray: np.ndarray, layers=(), opacity: float = 0.45, dim_outside: np.ndarray | None = None) -> np.ndarray:
    """RGB uint8 from a [0, 1] image and ``layers`` of (mask, color, "fill" | "edge")."""
    gray = np.asarray(gray, dtype=np.float32)
    if dim_outside is not None:
        gray = np.where(dim_outside, gray, gray * 0.35)
    rgb = np.repeat((np.clip(gray, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)
    opacity = float(min(max(opacity, 0.0), 1.0))
    for mask, color, mode in layers:
        if mask is None:
            continue
        mask = np.asarray(mask, dtype=bool)
        if mode == "edge":
            rgb[boundary(mask)] = color
        else:
            rgb[mask] = (rgb[mask] * (1 - opacity) + np.asarray(color) * opacity).astype(np.uint8)
    return rgb


def crop_box(liver: np.ndarray, margin: int = 12) -> tuple[slice, slice]:
    """Box around the liver (whole image when the liver is empty)."""
    rows, cols = np.flatnonzero(liver.any(axis=1)), np.flatnonzero(liver.any(axis=0))
    if rows.size == 0:
        return slice(0, liver.shape[0]), slice(0, liver.shape[1])
    return (slice(max(int(rows[0]) - margin, 0), min(int(rows[-1]) + margin + 1, liver.shape[0])),
            slice(max(int(cols[0]) - margin, 0), min(int(cols[-1]) + margin + 1, liver.shape[1])))


def stage_rgb(stage, liver: np.ndarray, reference: np.ndarray | None, *, show_reference: bool = True,
              show_prediction: bool = True, show_liver: bool = False, opacity: float = 0.45) -> np.ndarray:
    """RGB view of one stage (arrays in data orientation; transpose for display)."""
    gray = gray_for_stage(stage.key, stage.image, liver, stage.info)
    layers = []
    if stage.key == "threshold" and show_prediction:
        layers.append((stage.mask, RAW_MASK, "fill"))
    elif stage.key in ("morphology", "classification") and show_prediction:
        layers.append((stage.mask, PREDICTION, "fill"))
    elif stage.key == "detector" and show_prediction:
        layers.append((stage.mask, CANDIDATES, "edge"))
        layers.append((stage.info.get("final_mask"), PREDICTION, "fill"))
    elif stage.key == "result":
        if show_prediction:
            layers.append((stage.mask, PREDICTION, "fill"))
        if show_reference and reference is not None:
            layers.append((reference, REFERENCE, "edge"))
    if show_liver:
        layers.append((liver, LIVER, "edge"))
    dim = None if stage.key in ("hu", "result") else liver
    return compose(gray, layers, opacity, dim_outside=dim)


def side_by_side(left: np.ndarray, right: np.ndarray, gap: int = 6) -> np.ndarray:
    """Two RGB images next to each other (heights padded), separated by a dark gap."""
    height = max(left.shape[0], right.shape[0])
    def pad(image):
        out = np.full((height, image.shape[1], 3), 17, dtype=np.uint8)
        out[:image.shape[0]] = image
        return out
    return np.concatenate([pad(left), np.full((height, gap, 3), 17, np.uint8), pad(right)], axis=1)
