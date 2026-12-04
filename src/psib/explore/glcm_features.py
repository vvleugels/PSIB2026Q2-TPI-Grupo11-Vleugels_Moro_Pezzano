"""Dense local GLCM texture features for every liver pixel of an axial slice.

Contract (the same for training and prediction, never uses tumour labels):
the feature vector of a centre pixel ``c`` is exactly
``psib.core.features.extract_texture_features(image01, window(c) & liver)``
(symmetric, masked, ``levels`` grey levels, offsets averaged) plus intensity
statistics over ``window(c) & liver``. A pixel pair counts for an offset when
both endpoints lie inside the window and inside the liver.

Everything is computed with integral images (summed-area tables), so a whole
slice costs one cumulative sum per quantity instead of one GLCM per window.
Window size and pair distance are given in millimetres and converted to pixels
with the slice spacing, so they keep their physical meaning across scans.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Mapping

import numpy as np
from scipy import ndimage

from psib.core.preprocessing import normalize_slice_hu

TEXTURE_NAMES = ("contrast", "homogeneity", "energy", "correlation", "entropy")
INTENSITY_NAMES = ("hu", "local_mean_hu", "local_std_hu")
# Patient/slice-relative intensity (HU minus the median HU of the slice's liver) and the
# distance to the liver border, which separates partial-volume darkening at the edge.
CONTEXT_NAMES = ("hu_rel", "local_mean_rel", "border_mm")
FEATURE_NAMES = INTENSITY_NAMES + TEXTURE_NAMES + CONTEXT_NAMES
ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)


@dataclass(frozen=True)
class FeatureConfig:
    """Frozen extraction settings (stored in the model bundle)."""
    window_mm: float = 10.0
    distance_mm: float = 1.0
    levels: int = 16
    hu_center: float = 30.0          # texture image: HU window → [0, 1] (same window as the final method)
    hu_width: float = 150.0
    smoothing_sigma_mm: float = 0.0  # 0 = texture on the unsmoothed windowed image
    min_pairs: int = 40              # windows with fewer valid pairs abstain (no addition)
    hu_clip: tuple = (-100.0, 250.0)  # intensity features are clipped to this HU range

    def __post_init__(self):
        positive = (self.window_mm, self.distance_mm, self.hu_width, self.min_pairs)
        if not all(np.isfinite(v) and v > 0 for v in positive):
            raise ValueError("Window, distance, HU width and minimum pairs must be positive.")
        if self.levels < 2 or int(self.levels) != self.levels:
            raise ValueError("levels must be an integer >= 2")
        if not np.isfinite(self.hu_center) or not np.isfinite(self.smoothing_sigma_mm) or self.smoothing_sigma_mm < 0:
            raise ValueError("Invalid HU center or smoothing sigma")
        if len(self.hu_clip) != 2 or not np.isfinite(self.hu_clip).all() or self.hu_clip[0] >= self.hu_clip[1]:
            raise ValueError("Invalid HU clipping interval")

    def to_dict(self) -> dict:
        return {key: (list(value) if isinstance(value, tuple) else value) for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: Mapping) -> "FeatureConfig":
        values = dict(data)
        if "hu_clip" in values:
            values["hu_clip"] = tuple(values["hu_clip"])
        return cls(**values)


@dataclass
class SliceFeatures:
    features: dict[str, np.ndarray]          # full-size float maps, NaN outside the computed region
    valid: np.ndarray                        # liver pixels with enough pairs for texture
    window_px: tuple[int, int]
    distance_px: int
    offsets: list[tuple[int, int]] = field(default_factory=list)

    def matrix(self, names, mask: np.ndarray) -> np.ndarray:
        """Rows = pixels where ``mask`` is true, columns = ``names``."""
        return np.column_stack([self.features[name][mask] for name in names]) if names else \
            np.zeros((int(mask.sum()), 0))


def window_pixels(window_mm: float, spacing) -> tuple[int, int]:
    """Odd window size per axis (at least 3) for a physical window width."""
    sizes = []
    for step in spacing[:2]:
        size = max(3, int(round(window_mm / float(step))))
        sizes.append(size if size % 2 else size + 1)
    return sizes[0], sizes[1]


def distance_pixels(distance_mm: float, spacing) -> int:
    return max(1, int(round(distance_mm / float(np.mean(spacing[:2])))))


def offsets_for(distance: int) -> list[tuple[int, int]]:
    """(row, col) shifts, rounded exactly as in ``extract_texture_features``."""
    result = []
    for angle in ANGLES:
        shift = (int(round(distance * np.sin(angle))), int(round(distance * np.cos(angle))))
        if shift != (0, 0) and shift not in result:
            result.append(shift)
    return result


def physical_offsets(distance_mm: float, spacing) -> list[tuple[int, int]]:
    """Round each physical displacement on its own axis, including anisotropic scans."""
    result = []
    for angle in ANGLES:
        shift = (int(round(distance_mm * np.sin(angle) / spacing[0])),
                 int(round(distance_mm * np.cos(angle) / spacing[1])))
        if shift == (0, 0):
            axis = 0 if abs(np.sin(angle)) >= abs(np.cos(angle)) else 1
            shift = (1, 0) if axis == 0 else (0, 1)
        if shift not in result:
            result.append(shift)
    return result


def texture_image(hu: np.ndarray, liver: np.ndarray, config: FeatureConfig, spacing) -> np.ndarray:
    image = normalize_slice_hu(hu, {"enabled": True, "center": config.hu_center, "width": config.hu_width},
                               liver_mask=liver).astype(np.float64)
    if config.smoothing_sigma_mm > 0:
        sigma = [config.smoothing_sigma_mm / float(step) for step in spacing[:2]]
        image = np.clip(ndimage.gaussian_filter(image, sigma), 0.0, 1.0)
    return image


def _box_sums(values: np.ndarray, half: tuple[int, int], shift: tuple[int, int]) -> np.ndarray:
    """For every centre, the exact sum of ``values`` over the source pixels of its window whose
    partner (shifted by ``shift``) is also inside the window. Values outside the array count as 0,
    so a zero-padded summed-area table gives every sum with plain slicing (no clipping)."""
    height, width = values.shape[-2:]
    pad = (half[0] + 1, half[1] + 1)
    table = np.zeros(values.shape[:-2] + (height + 2 * pad[0] + 1, width + 2 * pad[1] + 1),
                     dtype=np.int32 if values.dtype.kind in "biu" else np.float64)
    table[..., 1 + pad[0]:1 + pad[0] + height, 1 + pad[1]:1 + pad[1] + width] = values
    np.cumsum(table, axis=-2, out=table)
    np.cumsum(table, axis=-1, out=table)
    # rows [c - h + max(0,-d), c + h - max(0,d) + 1) in original coordinates, shifted by pad.
    r0 = pad[0] - half[0] + max(0, -shift[0])
    r1 = pad[0] + half[0] - max(0, shift[0]) + 1
    c0 = pad[1] - half[1] + max(0, -shift[1])
    c1 = pad[1] + half[1] - max(0, shift[1]) + 1
    return (table[..., r1:r1 + height, c1:c1 + width] - table[..., r0:r0 + height, c1:c1 + width]
            - table[..., r1:r1 + height, c0:c0 + width] + table[..., r0:r0 + height, c0:c0 + width])


def local_glcm_features(hu: np.ndarray, liver: np.ndarray, spacing, config: FeatureConfig = FeatureConfig(),
                        image01: np.ndarray | None = None) -> SliceFeatures:
    """Per-pixel features inside the liver (see module docstring for the exact contract)."""
    hu = np.asarray(hu, dtype=np.float64)
    liver = np.asarray(liver, dtype=bool)
    if hu.shape != liver.shape or hu.ndim != 2:
        raise ValueError("hu y liver deben ser 2D y de igual forma.")
    spacing = np.asarray(spacing, float)
    if spacing.size < 2 or not np.isfinite(spacing[:2]).all() or (spacing[:2] <= 0).any():
        raise ValueError("Positive finite in-plane spacing is required")
    if not np.isfinite(hu).all():
        raise ValueError("HU values must be finite")
    window = window_pixels(config.window_mm, spacing)
    distance = distance_pixels(config.distance_mm, spacing)
    offsets = physical_offsets(config.distance_mm, spacing)
    features = {name: np.full(hu.shape, np.nan) for name in FEATURE_NAMES}
    valid_full = np.zeros(hu.shape, dtype=bool)
    if not liver.any():
        return SliceFeatures(features, valid_full, window, distance, offsets)

    # Work on the liver bounding box plus half a window (centres outside the liver are not needed,
    # but their windows may reach liver pixels up to half a window away).
    half = (window[0] // 2, window[1] // 2)
    rows, cols = np.flatnonzero(liver.any(axis=1)), np.flatnonzero(liver.any(axis=0))
    box = (slice(max(int(rows[0]) - half[0], 0), min(int(rows[-1]) + half[0] + 1, hu.shape[0])),
           slice(max(int(cols[0]) - half[1], 0), min(int(cols[-1]) + half[1] + 1, hu.shape[1])))
    mask = liver[box]
    image = (texture_image(hu, liver, config, spacing) if image01 is None else np.asarray(image01, float))[box]
    levels = int(config.levels)
    quantized = np.minimum((image * levels).astype(np.int64), levels - 1)
    height, width = mask.shape

    # Intensity statistics over window ∩ liver.
    clipped = np.clip(hu[box], *config.hu_clip)
    count = _box_sums(mask.astype(np.int64), half, (0, 0)).astype(float)
    total = _box_sums(np.where(mask, clipped, 0.0), half, (0, 0))
    squares = _box_sums(np.where(mask, clipped ** 2, 0.0), half, (0, 0))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
        std = np.sqrt(np.maximum(squares / count - mean ** 2, 0.0))

    sums = {name: np.zeros((height, width)) for name in TEXTURE_NAMES}
    used_offsets = np.zeros((height, width))
    pairs_total = np.zeros((height, width))
    for dr, dc in offsets:
        if abs(dr) >= min(height, window[0]) or abs(dc) >= min(width, window[1]):
            continue
        # Source pixels whose partner (r + dr, c + dc) is inside the box and both are liver.
        valid = np.zeros((height, width), dtype=bool)
        partner = np.zeros((height, width), dtype=np.int64)
        rs = slice(max(0, -dr), min(height, height - dr))
        cs = slice(max(0, -dc), min(width, width - dc))
        rt = slice(rs.start + dr, rs.stop + dr)
        ct = slice(cs.start + dc, cs.stop + dc)
        valid[rs, cs] = mask[rs, cs] & mask[rt, ct]
        if not valid.any():
            continue
        partner[rs, cs] = quantized[rt, ct]
        a = np.where(valid, quantized, 0).astype(np.float64)
        b = np.where(valid, partner, 0).astype(np.float64)
        diff2 = (a - b) ** 2
        def box_sum(values, shift=(dr, dc)):
            return _box_sums(values, half, shift)

        n = box_sum(valid.astype(np.int64)).astype(float)
        has = n > 0
        with np.errstate(invalid="ignore", divide="ignore"):
            contrast = box_sum(np.where(valid, diff2, 0.0)) / n
            homogeneity = box_sum(np.where(valid, 1.0 / (1.0 + diff2), 0.0)) / n
            mu = (box_sum(a) + box_sum(b)) / (2 * n)
            second = (box_sum(a * a) + box_sum(b * b)) / (2 * n)
            cross = box_sum(a * b) / n
            variance = np.maximum(second - mu ** 2, 0.0)
            correlation = np.where(variance > 1e-12, (cross - mu ** 2) / np.where(variance > 1e-12, variance, 1.0),
                                   1.0)
        # Energy and entropy need the count of each unordered grey-level pair.
        low_code = np.minimum(quantized, partner)
        high_code = np.maximum(quantized, partner)
        code = low_code * levels + high_code
        present = np.unique(code[valid])
        # Symmetric matrix: a diagonal cell holds m/n; an off-diagonal pair holds m/(2n) in two cells.
        #   ASM     = (Σ_diag m² + ½ Σ_off m²) / n²
        #   entropy = log2 n − (Σ m·log2 m − Σ_off m) / n        (Σ m = n)
        # Integer counts are bounded by the window area, so m² and m·log2 m come from lookup tables.
        top = window[0] * window[1] + 1
        squares_lut = np.arange(top, dtype=np.float64) ** 2
        xlogx_lut = np.zeros(top)
        xlogx_lut[1:] = np.arange(1, top) * np.log2(np.arange(1, top))
        square_sum = np.zeros(mask.shape)
        xlogx_sum = np.zeros(mask.shape)
        off_diagonal = np.zeros(mask.shape)
        # Bound memory independently of gray-level count; never materialize all pair maps.
        for start in range(0, len(present), 8):
            batch = present[start:start + 8]
            counts = box_sum((code[None] == batch[:, None, None]) & valid[None])
            diagonal = (batch // levels) == (batch % levels)
            weights = np.where(diagonal, 1.0, 0.5)
            square_sum += (weights[:, None, None] * squares_lut[counts]).sum(axis=0)
            xlogx_sum += xlogx_lut[counts].sum(axis=0)
            off_diagonal += counts[~diagonal].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            asm = square_sum / n ** 2
            entropy = np.log2(n) - (xlogx_sum - off_diagonal) / n
        for name, values in (("contrast", contrast), ("homogeneity", homogeneity), ("energy", np.sqrt(asm)),
                             ("correlation", correlation), ("entropy", entropy)):
            sums[name] += np.where(has, values, 0.0)
        used_offsets += has
        pairs_total += n

    region = mask  # features are reported for liver centres only
    with np.errstate(invalid="ignore", divide="ignore"):
        for name in TEXTURE_NAMES:
            features[name][box] = np.where(region & (used_offsets > 0), sums[name] / used_offsets, np.nan)
    features["hu"][box] = np.where(region, clipped, np.nan)
    features["local_mean_hu"][box] = np.where(region, mean, np.nan)
    features["local_std_hu"][box] = np.where(region, std, np.nan)
    median = float(np.median(clipped[region]))
    features["hu_rel"][box] = np.where(region, clipped - median, np.nan)
    features["local_mean_rel"][box] = np.where(region, mean - median, np.nan)
    border = ndimage.distance_transform_edt(np.pad(region, 1), sampling=tuple(float(s) for s in spacing[:2]))
    features["border_mm"][box] = np.where(region, border[1:-1, 1:-1], np.nan)
    valid_full[box] = region & (pairs_total >= config.min_pairs)
    return SliceFeatures(features, valid_full, window, distance, offsets)
