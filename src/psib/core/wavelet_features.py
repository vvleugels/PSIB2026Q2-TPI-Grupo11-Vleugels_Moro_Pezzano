"""Local energy of undecimated 2D Haar wavelets for liver texture classification."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from psib.explore.glcm_features import _box_sums, window_pixels, texture_image

WAVELET_NAMES = tuple(f"haar_{direction}_level{level}" for level in (1, 2)
                      for direction in ("horizontal", "vertical", "diagonal"))


def haar_features(hu, liver, spacing, config):
    """Local mean squared Haar detail coefficients at two scales, in image coordinates.

    No labels are used. Extend the closest liver intensity outside the ROI to limit
    artificial edges at the mask boundary. No downsampling keeps maps aligned.
    """
    liver = np.asarray(liver, bool)
    if not liver.any():
        return {name: np.full(liver.shape, np.nan) for name in WAVELET_NAMES}
    image = texture_image(np.asarray(hu), liver, config, spacing)
    nearest = ndimage.distance_transform_edt(~liver, return_distances=False, return_indices=True)
    image = image[tuple(nearest)]
    window = window_pixels(config.window_mm, spacing)
    half = tuple(n // 2 for n in window)
    count = _box_sums(liver.astype(np.int32), half, (0, 0))
    maps = {}
    approximation = image
    for level in (1, 2):
        # Haar filters expanded by inserting zeros between coefficients.
        step = 2 ** (level - 1)
        low = np.zeros(step + 1); low[0] = low[-1] = 1 / np.sqrt(2)
        high = np.zeros(step + 1); high[0] = 1 / np.sqrt(2); high[-1] = -1 / np.sqrt(2)
        for direction, row, col in (("horizontal", high, low), ("vertical", low, high),
                                    ("diagonal", high, high)):
            detail = ndimage.convolve1d(ndimage.convolve1d(approximation, row, axis=0, mode="reflect"),
                                        col, axis=1, mode="reflect")
            energy = _box_sums(np.where(liver, detail ** 2, 0.0), half, (0, 0))
            maps[f"haar_{direction}_level{level}"] = np.where(liver, energy / np.maximum(count, 1), np.nan)
        approximation = ndimage.convolve1d(ndimage.convolve1d(approximation, low, axis=0, mode="reflect"),
                                           low, axis=1, mode="reflect")
    return maps
