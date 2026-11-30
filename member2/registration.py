"""
Image registration for plant growth frames (Team Member 2).

Pipeline:

    1. Harris corners on the background of frame 1
    2. NCC template search for each corner in frame k, within a bounded
       search window
    3. Normalized DLT homography from the matched points
    4. Projection / reprojection error, and warping by
       projecting every pixel of frame k forward with H
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import convolve, maximum_filter


# --------------------------------------------------------------------------
# 1. Interest points: Harris corner detector
# --------------------------------------------------------------------------
def gaussian_kernel(sig):
    r = int(np.ceil(3 * sig))
    x, y = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1))
    G = np.exp(-(x**2 + y**2) / (2 * sig**2))
    return G / G.sum()


def harris_response(gray, sigI=1.5, sigD=0.7, alpha=0.05):
    r = int(np.ceil(3 * sigD))
    x, y = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1))
    GD = gaussian_kernel(sigD)
    Gx = -x / sigD**2 * GD
    Gy = -y / sigD**2 * GD
    Ix = convolve(gray, Gx, mode="reflect")
    Iy = convolve(gray, Gy, mode="reflect")
    G = gaussian_kernel(sigI)
    A = convolve(Ix * Ix, G, mode="reflect")
    B = convolve(Ix * Iy, G, mode="reflect")
    C = convolve(Iy * Iy, G, mode="reflect")
    return A * C - B**2 - alpha * (A + C) ** 2


def harris_corners(gray, n_max=300, nms_size=9, border=12, mask=None):
    """Return (N,2) array of (row, col) corner locations, strongest first.

    Non-maximum suppression: keep a pixel only if it has the largest
    R in its neighbourhood (and R > 0).
    mask: optional boolean array; corners are only kept where mask is True.
          Used to EXCLUDE the plant (it changes between frames) so that
          features come from the static pot rim / tray.
    """
    R = harris_response(gray)
    peaks = (R == maximum_filter(R, size=nms_size)) & (R > 0)
    peaks[:border, :] = peaks[-border:, :] = False
    peaks[:, :border] = peaks[:, -border:] = False
    if mask is not None:
        peaks &= mask
    rows, cols = np.nonzero(peaks)
    order = np.argsort(R[rows, cols])[::-1][:n_max]
    return np.stack([rows[order], cols[order]], axis=1)


# --------------------------------------------------------------------------
# 2. Matching: NCC template search in a bounded search window
# --------------------------------------------------------------------------
def ncc_search(ref_gray, mov_gray, pts, half=15, radius=30, min_ncc=0.85):
    """Find each reference corner's patch in the moving frame.

    For every corner (r, c) in the reference frame, take the (2*half+1)^2
    patch around it as a template and slide it over the moving frame within
    +-radius pixels of (r, c), scoring each position with

        NCC = sum(P' * T') / (||P'|| * ||T'||)      (P', T' = mean-subtracted)

    The best-scoring position is kept
    if its NCC is at least min_ncc.

    Returns src (moving-frame x,y), dst (reference x,y), and the NCC scores.
    """
    H, W = ref_gray.shape
    src, dst, scores = [], [], []
    for r, c in pts:
        if (r - half - radius < 0 or c - half - radius < 0 or
                r + half + radius >= H or c + half + radius >= W):
            continue
        T = ref_gray[r - half:r + half + 1, c - half:c + half + 1]
        T = T - T.mean()
        region = mov_gray[r - half - radius:r + half + radius + 1,
                          c - half - radius:c + half + radius + 1]
        # All candidate patches at once: P[i, j] is the patch whose top-left
        # corner is at offset (i, j) in `region` (same as a double loop over every offset).
        P = sliding_window_view(region, T.shape)
        P = P - P.mean(axis=(2, 3), keepdims=True)
        denom = np.linalg.norm(P, axis=(2, 3)) * np.linalg.norm(T)
        ncc = (P * T).sum(axis=(2, 3)) / (denom + 1e-12)
        i, j = np.unravel_index(ncc.argmax(), ncc.shape)
        if ncc[i, j] >= min_ncc:
            # patch centre in the moving frame = (r - radius + i, c - radius + j)
            src.append([c - radius + j, r - radius + i])
            dst.append([c, r])
            scores.append(ncc[i, j])
    return (np.array(src, float).reshape(-1, 2),
            np.array(dst, float).reshape(-1, 2),
            np.array(scores))


# --------------------------------------------------------------------------
# 3. Homography: normalized DLT
# --------------------------------------------------------------------------
def _normalize(pts):
    mean = pts.mean(axis=0)
    scale = np.sqrt(2) / np.mean(np.linalg.norm(pts - mean, axis=1))
    T = np.array([[scale, 0, -scale * mean[0]],
                  [0, scale, -scale * mean[1]],
                  [0, 0, 1]])
    ph = np.c_[pts, np.ones(len(pts))] @ T.T
    return ph[:, :2], T


def fit_homography(src, dst):
    """src, dst: (N,2) arrays of (x, y). Returns H with dst ~ H @ src."""
    s, Ts = _normalize(src)
    d, Td = _normalize(dst)
    A = []
    for (x1, y1), (x2, y2) in zip(s, d):
        A.append([-x1, -y1, -1, 0, 0, 0, x2 * x1, x2 * y1, x2])
        A.append([0, 0, 0, -x1, -y1, -1, y2 * x1, y2 * y1, y2])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ Hn @ Ts
    return H / H[2, 2]


def project(H, pts):
    """Apply H to (N,2) points: homogeneous coords -> multiply -> divide."""
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    return ph[:, :2] / ph[:, 2:3]


def reprojection_error(H, src, dst):
    """Per-point Euclidean reprojection error in pixels."""
    return np.linalg.norm(project(H, src) - dst, axis=1)


# --------------------------------------------------------------------------
# 4. Put it together
# --------------------------------------------------------------------------
def register(ref_gray, mov_gray, ref_mask=None, n_corners=300):
    """Estimate H mapping `mov` (x,y) coordinates into the `ref` frame.

    ref_mask: True on the static background of the reference frame; corners
              are only taken from there.
    Returns H and a dict of diagnostics (matches, errors).
    """
    p_ref = harris_corners(ref_gray, n_max=n_corners, mask=ref_mask)
    src, dst, scores = ncc_search(ref_gray, mov_gray, p_ref)
    info = dict(n_corners=len(p_ref), n_matches=len(src), src=src, dst=dst,
                scores=scores, rmse_before=np.nan, rmse_after=np.nan)
    if len(src) < 4:                    # a homography needs >= 4 points
        print("  warning: fewer than 4 matches, frame left unregistered")
        return np.eye(3), info
    H = fit_homography(src, dst)
    err_before = np.linalg.norm(src - dst, axis=1)
    err_after = reprojection_error(H, src, dst)
    info.update(rmse_before=float(np.sqrt(np.mean(err_before ** 2))),
                rmse_after=float(np.sqrt(np.mean(err_after ** 2))))
    return H, info


def warp_to_ref(img, H, out_shape):
    """Warp an image (or mask) into the reference frame using H (mov->ref).

    Forward mapping: project every pixel (x, y) of the moving image with H,
    round to the nearest pixel, and copy its value there. Pixels that land
    outside the output are dropped; output pixels that nothing lands on stay
    0 / False. If two pixels land on the same spot, the later one wins.
    (Frames here differ by a few pixels of shift, so this leaves very few
    empty pixels.)
    """
    h, w = out_shape[:2]
    ys, xs = np.indices(img.shape[:2])
    pts = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float64)
    dst = project(H, pts)
    tx = np.round(dst[:, 0]).astype(int)
    ty = np.round(dst[:, 1]).astype(int)
    inside = (tx >= 0) & (tx < w) & (ty >= 0) & (ty < h)
    out = np.zeros((h, w) + img.shape[2:], dtype=img.dtype)
    out[ty[inside], tx[inside]] = img[ys.ravel()[inside], xs.ravel()[inside]]
    return out
