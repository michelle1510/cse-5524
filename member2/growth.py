"""
Growth / shape measurements on a binary plant mask (Team Member 2).

`placeholder_segment` is ONLY a stand-in until Team Member 1's segmentation
is ready -- swap it out for their function.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2hsv
from skimage.measure import find_contours, perimeter
from skimage.morphology import convex_hull_image, disk, remove_small_objects


def placeholder_segment(rgb):
    """HSV hue threshold + cleanup. Replace with Member 1's segmentation.

    Leaves have hue ~90-100 deg; the moss that grows on the soil in later
    frames is yellower (~60-75 deg), so a plain excess-green threshold leaks
    into the moss. Thresholding hue > 80 deg separates them.
    """
    hsv = rgb2hsv(rgb)
    hue = hsv[..., 0] * 360
    mask = (hue > 80) & (hue < 160) & (hsv[..., 1] > 0.3) & (hsv[..., 2] > 0.3)
    mask = ndi.binary_opening(mask, structure=disk(2))
    mask = remove_small_objects(mask, max_size=200)
    # leaves can be disconnected (thin stems are missed), so keep every
    # remaining component rather than just the largest one
    return ndi.binary_fill_holes(mask)


def similitude_moments(mask):
    """7 similitude (scale/translation-invariant) moments -- from HW4."""
    img = mask.astype(np.float64)
    rows, cols = np.indices(img.shape)
    m00 = img.sum()
    rbar, cbar = (rows * img).sum() / m00, (cols * img).sum() / m00
    out = []
    for i, j in [(0, 2), (0, 3), (1, 1), (1, 2), (2, 0), (2, 1), (3, 0)]:
        mu = ((rows - rbar) ** i * (cols - cbar) ** j * img).sum()
        out.append(mu / m00 ** ((i + j) / 2 + 1))
    return out


def pca_axes(mask):
    """PCA on the (x,y) coordinates of plant pixels (HW4 eigen-analysis).

    Returns centroid, eigenvalues (desc), eigenvectors, and the extent of the
    plant along each principal axis (a rotation-invariant length / width).
    """
    r, c = np.nonzero(mask)
    X = np.stack([c, r], axis=1).astype(np.float64)
    mu = X.mean(axis=0)
    Y = X - mu
    cov = Y.T @ Y / (len(Y) - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    proj = Y @ vecs
    extent = proj.max(axis=0) - proj.min(axis=0)
    return mu, vals, vecs, extent


def measure(mask, px_per_mm=None):
    """Return a dict of growth descriptors for one binary plant mask."""
    area = int(mask.sum())
    rows, cols = np.nonzero(mask)
    hull = convex_hull_image(mask)
    hull_area = int(hull.sum())
    perim = perimeter(mask)
    mu, vals, vecs, extent = pca_axes(mask)
    d = dict(
        area_px=area,
        bbox_h=int(rows.max() - rows.min() + 1),
        bbox_w=int(cols.max() - cols.min() + 1),
        hull_area_px=hull_area,
        solidity=area / hull_area,                 # area / convex hull area
        perimeter_px=perim,
        circularity=4 * np.pi * area / perim**2,   # 1 = perfect circle
        pca_length=float(extent[0]),
        pca_width=float(extent[1]),
        elongation=float(np.sqrt(vals[0] / vals[1])),
        orientation_deg=float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))),
        centroid_x=float(mu[0]), centroid_y=float(mu[1]),
        diameter_px=float(2 * np.sqrt(hull_area / np.pi)),
    )
    for k, v in enumerate(similitude_moments(mask)):
        d[f"sim_moment_{k+1}"] = v
    if px_per_mm:
        d["area_mm2"] = area / px_per_mm**2
    return d


def boundaries(mask):
    """All contours of the mask, each an (N,2) array of (row, col)."""
    return find_contours(mask.astype(float), 0.5)
