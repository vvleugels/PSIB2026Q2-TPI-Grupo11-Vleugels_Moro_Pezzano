"""Triangle surface of a 3D mask, simplified to a face budget (for interactive viewing)."""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes


def surface_mesh(mask: np.ndarray, spacing_mm, max_faces: int = 15000,
                 origin_voxels=(0, 0, 0)) -> tuple[np.ndarray, np.ndarray, int]:
    """Marching-cubes surface of ``mask`` in millimetres, with at most ``max_faces`` triangles.

    The sampling step grows (1, 2, 3…) until the mesh fits the budget, so large tumours keep
    their shape with fewer, larger triangles. ``origin_voxels`` shifts a cropped mask back to
    volume coordinates. Returns ``(vertices, faces, step)``; an empty mask gives empty arrays.
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 3:
        raise ValueError("mask debe ser un volumen 3D.")
    spacing = np.asarray(spacing_mm, dtype=float)
    if not mask.any():
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=int), 0
    box = ndimage.find_objects(mask.astype(np.uint8))[0]
    padded = np.pad(mask[box], 1).astype(np.uint8)   # padding closes the surface at the box border
    # Faces ≈ 2 × boundary voxels / step²: start near the budget, then refine.
    boundary = int(np.count_nonzero(mask[box] & ~ndimage.binary_erosion(mask[box])))
    step = max(1, math.ceil(math.sqrt(2 * boundary / max(max_faces, 1))))
    while True:
        try:
            vertices, faces, _, _ = marching_cubes(padded, level=0.5, spacing=tuple(spacing), step_size=step)
        except (RuntimeError, ValueError):   # too coarse for a tiny component: fall back to step 1
            vertices, faces, _, _ = marching_cubes(padded, level=0.5, spacing=tuple(spacing), step_size=1)
            step = 1
            break
        if len(faces) <= max_faces or step >= 8:
            break
        step += 1
    offset = (np.asarray([s.start for s in box]) + np.asarray(origin_voxels) - 1) * spacing
    return vertices + offset, faces, step
