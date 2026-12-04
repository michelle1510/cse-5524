"""Plant segmentation and boundary extraction for RGB images."""

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries


def _green_mask(rgb, threshold):
    total = rgb.sum(axis=2)
    # Chromaticity reduces sensitivity to uniform changes in illumination.
    return (
        ((rgb[..., 1] - rgb[..., 0]) > threshold * total)
        & (rgb[..., 1] > rgb[..., 2])
        & (total > 0.18)
    )


def segment_stages(rgb, threshold=0.16, sigma=1.0, min_area=200, max_hole_area=64):
    """Return raw, Gaussian-filtered, and cleaned boolean plant masks.

    The input must be an H x W x 3 uint8 RGB image. Parameters are in
    normalized color units (threshold), pixels (sigma), and pixels squared
    (component and hole areas).
    """
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("rgb must be a non-empty H x W x 3 uint8 array")
    if not 0 <= threshold < 1 or sigma < 0 or min_area < 1 or max_hole_area < 0:
        raise ValueError("invalid segmentation parameters")

    image = rgb.astype(np.float64) / 255.0
    raw = _green_mask(image, threshold)
    filtered = _green_mask(ndi.gaussian_filter(image, sigma=(sigma, sigma, 0)), threshold)

    labels, count = ndi.label(filtered, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = sizes >= min_area
    keep[0] = False
    cleaned = keep[labels]

    # Fill only small enclosed holes, leaving larger gaps between leaves intact.
    holes = ndi.binary_fill_holes(cleaned) & ~cleaned
    hole_labels, count = ndi.label(holes)
    hole_sizes = np.bincount(hole_labels.ravel(), minlength=count + 1)
    fill = hole_sizes <= max_hole_area
    fill[0] = False
    cleaned |= fill[hole_labels]
    return {"raw": raw, "filtered": filtered, "cleaned": cleaned}


def segment(rgb, **kwargs):
    """Return an H x W boolean mask compatible with member2's pipeline."""
    return segment_stages(rgb, **kwargs)["cleaned"]


def plant_boundary(mask):
    """Return inner boundary pixels, including boundaries at image edges."""
    mask = np.asarray(mask)
    if mask.ndim != 2 or mask.dtype != bool:
        raise ValueError("mask must be a two-dimensional boolean array")
    padded = np.pad(mask, 1)
    return find_boundaries(padded, mode="inner")[1:-1, 1:-1]
