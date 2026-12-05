"""
Segmentation stand-in and growth measurements on a binary plant mask.
"""
import numpy as np
from skimage.measure import label, regionprops, regionprops_table


def placeholder_segment(rgb, thresh=35, min_area=200):
    """Threshold + connected components.
    Label the connected components and drop the noise.
    """
    x = rgb.astype(np.float64)
    mask = (x[..., 1] - x[..., 0]) > thresh
    labels = label(mask)
    props = regionprops_table(labels, properties=["label", "area"])
    keep = props["label"][props["area"] >= min_area]
    return np.isin(labels, keep)


def similitude_moments(mask):
    """7 similitude moments."""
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
    """PCA on the (x,y) coordinates of plant pixels.
    Returns centroid, eigenvalues (largest first), eigenvectors, extent.
    """
    r, c = np.nonzero(mask)
    X = np.stack([c, r], axis=1).astype(np.float64)
    m = X.mean(axis=0)
    Y = X - m
    K = np.cov(Y, rowvar=False)
    V, U = np.linalg.eigh(K)        # K is symmetric -> real eigenvalues/vectors
    order = np.argsort(V)[::-1]
    V, U = V[order], U[:, order]
    Y_rot = Y @ U
    extent = Y_rot.max(axis=0) - Y_rot.min(axis=0)
    return m, V, U, extent


def measure(mask, px_per_mm=None):
    """Return a dict of growth descriptors for one binary plant mask."""
    # Treat the whole plant as one region (label 1) for regionprops
    props = regionprops(mask.astype(np.uint8))[0]
    min_r, min_c, max_r, max_c = props.bbox
    m, V, U, extent = pca_axes(mask)
    d = dict(
        area_px=int(props.area),                     # projected leaf area
        bbox_h=int(max_r - min_r),
        bbox_w=int(max_c - min_c),
        convex_area_px=int(props.area_convex),       # area of the convex hull
        centroid_x=float(m[0]), centroid_y=float(m[1]),
        pca_length=float(extent[0]),                 # along the major axis
        pca_width=float(extent[1]),                  # along the minor axis
        # an axis has no direction, so fold the angle into [-90, 90)
        orientation_deg=float((np.degrees(np.arctan2(U[1, 0], U[0, 0])) + 90) % 180 - 90),
    )
    for k, v in enumerate(similitude_moments(mask)):
        d[f"sim_moment_{k+1}"] = v
    if px_per_mm:
        d["area_mm2"] = d["area_px"] / px_per_mm**2
    return d
