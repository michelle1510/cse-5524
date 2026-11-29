"""
Image registration for plant growth frames (Team Member 2).

Pipeline:  Harris corners (HW8)  ->  NCC patch matching (HW7)
           ->  RANSAC + normalized DLT homography (HW10)  ->  warp

Only numpy / scipy / scikit-image are used (no OpenCV), so every step is
something we implemented in class.
"""
import numpy as np
from scipy.ndimage import convolve, maximum_filter
from skimage.transform import ProjectiveTransform, warp


# --------------------------------------------------------------------------
# 1. Interest points: Harris corner detector (adapted from HW8)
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


def harris_corners(gray, n_max=500, nms_size=9, border=12, mask=None):
    """Return (N,2) array of (row, col) corner locations.

    mask: optional boolean array; corners are only kept where mask is True.
          Use this to EXCLUDE the plant (it changes between frames) so that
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
# 2. Feature matching: normalized cross-correlation of patches (HW7 / HW10)
# --------------------------------------------------------------------------
def extract_patches(gray, pts, half=7):
    P = np.array([gray[r - half:r + half + 1, c - half:c + half + 1].ravel()
                  for r, c in pts], dtype=np.float64)
    P -= P.mean(axis=1, keepdims=True)
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-12
    return P  # rows are zero-mean, unit-norm -> dot product == NCC


def match_ncc(gray1, pts1, gray2, pts2, half=7, min_ncc=0.8,
              max_disp=60, ratio=0.9):
    """Mutual-best NCC matches with a ratio test and a max displacement."""
    P1 = extract_patches(gray1, pts1, half)
    P2 = extract_patches(gray2, pts2, half)
    S = P1 @ P2.T                                   # NCC score matrix
    d = np.linalg.norm(pts1[:, None, :] - pts2[None, :, :], axis=2)
    S[d > max_disp] = -1                            # frames are roughly aligned
    best12 = S.argmax(axis=1)
    best21 = S.argmax(axis=0)
    matches = []
    for i, j in enumerate(best12):
        if best21[j] != i or S[i, j] < min_ncc:
            continue
        row = np.sort(S[i])[::-1]
        if len(row) > 1 and row[1] > ratio * row[0]:  # ambiguous match
            continue
        matches.append((i, j))
    return np.array(matches, dtype=int).reshape(-1, 2)


# --------------------------------------------------------------------------
# 3. Homography: normalized DLT (HW10) + RANSAC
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
    ph = np.c_[pts, np.ones(len(pts))] @ H.T
    return ph[:, :2] / ph[:, 2:3]


def ransac_homography(src, dst, n_iter=2000, thresh=2.0, seed=0):
    rng = np.random.default_rng(seed)
    best_inliers = np.zeros(len(src), bool)
    if len(src) < 4:
        return np.eye(3), best_inliers
    for _ in range(n_iter):
        idx = rng.choice(len(src), 4, replace=False)
        try:
            H = fit_homography(src[idx], dst[idx])
        except np.linalg.LinAlgError:
            continue
        err = np.linalg.norm(project(H, src) - dst, axis=1)
        inliers = err < thresh
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    if best_inliers.sum() < 4:
        return np.eye(3), best_inliers
    return fit_homography(src[best_inliers], dst[best_inliers]), best_inliers


def reprojection_error(H, src, dst):
    """Per-point Euclidean error in pixels (use for evaluation)."""
    return np.linalg.norm(project(H, src) - dst, axis=1)


# --------------------------------------------------------------------------
# 4. Put it together
# --------------------------------------------------------------------------
def register(ref_gray, mov_gray, ref_mask=None, mov_mask=None):
    """Estimate H mapping `mov` (x,y) coordinates into the `ref` frame.

    Returns H, a dict of diagnostics (matches, inliers, errors).
    """
    p_ref = harris_corners(ref_gray, mask=ref_mask)
    p_mov = harris_corners(mov_gray, mask=mov_mask)
    m = match_ncc(mov_gray, p_mov, ref_gray, p_ref)
    src = p_mov[m[:, 0]][:, ::-1].astype(float)   # (row,col) -> (x,y)
    dst = p_ref[m[:, 1]][:, ::-1].astype(float)
    H, inl = ransac_homography(src, dst)
    err_before = np.linalg.norm(src - dst, axis=1)
    err_after = reprojection_error(H, src, dst)
    info = dict(n_corners=(len(p_ref), len(p_mov)), n_matches=len(m),
                n_inliers=int(inl.sum()), src=src, dst=dst, inliers=inl,
                rmse_before=float(np.sqrt(np.mean(err_before[inl] ** 2))) if inl.any() else np.nan,
                rmse_after=float(np.sqrt(np.mean(err_after[inl] ** 2))) if inl.any() else np.nan)
    return H, info


def warp_to_ref(img, H, out_shape):
    """Warp an image (or mask) into the reference frame using H (mov->ref)."""
    tform = ProjectiveTransform(matrix=H)
    order = 0 if img.dtype == bool else 1
    return warp(img, tform.inverse, output_shape=out_shape[:2],
                order=order, preserve_range=True)
