"""
End-to-end starter for Team Member 2.

    cd cse-5524
    python member2/run_pipeline.py

For every frame: segment (placeholder) -> register to frame 1 using
background-only features -> warp mask -> measure growth. Writes a CSV and
figures to outputs/.
"""
import csv
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

sys.path.insert(0, os.path.dirname(__file__))
from growth import boundaries, measure, placeholder_segment  # noqa: E402
from registration import register, warp_to_ref  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = sorted(glob.glob(os.path.join(ROOT, "CVPPP_pics", "*_rgb.png")))
OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)


def load(path):
    rgb = np.array(Image.open(path).convert("RGB"))
    gray = rgb.astype(np.float64).mean(axis=2)
    return rgb, gray


def main():
    ref_rgb, ref_gray = load(FRAMES[0])
    ref_mask = placeholder_segment(ref_rgb)
    # Features only from the static background (not the growing plant)
    ref_bg = ~binary_dilation(ref_mask, iterations=10)

    rows, overlays = [], []
    for k, path in enumerate(FRAMES):
        rgb, gray = load(path)
        mask = placeholder_segment(rgb)
        if k == 0:
            H, info = np.eye(3), dict(n_matches=0, n_inliers=0,
                                      rmse_before=0.0, rmse_after=0.0)
        else:
            bg = ~binary_dilation(mask, iterations=10)
            H, info = register(ref_gray, gray, ref_bg, bg)
        mask_reg = warp_to_ref(mask, H, ref_gray.shape) > 0.5
        rgb_reg = warp_to_ref(rgb.astype(np.float64), H, ref_rgb.shape).astype(np.uint8)

        m = measure(mask_reg)
        m.update(frame=k + 1, file=os.path.basename(path),
                 n_matches=info["n_matches"], n_inliers=info["n_inliers"],
                 reg_rmse_before=info["rmse_before"], reg_rmse_after=info["rmse_after"])
        rows.append(m)
        overlays.append((rgb_reg, mask_reg))
        print(f"frame {k+1:2d}: area={m['area_px']:6d}px  "
              f"inliers={info['n_inliers']:3d}/{info['n_matches']:3d}  "
              f"RMSE {info['rmse_before']:.2f} -> {info['rmse_after']:.2f}px")

    # ---- Growth as a percentage (scale-free, so no pixel calibration needed)
    # *_growth_pct: % change relative to frame 1 (0% at frame 1, 100% = doubled)
    # area_step_pct: % change in leaf area since the previous frame
    size_keys = ["area_px", "hull_area_px", "pca_length", "pca_width", "diameter_px"]
    for k, r in enumerate(rows):
        for key in size_keys:
            name = key.replace("_px", "")
            r[f"{name}_growth_pct"] = 100 * (r[key] / rows[0][key] - 1)
        prev = rows[k - 1]["area_px"] if k > 0 else r["area_px"]
        r["area_step_pct"] = 100 * (r["area_px"] / prev - 1)
    for r in rows:
        print(f"frame {r['frame']:2d}: area {r['area_growth_pct']:+7.1f}% vs frame 1, "
              f"{r['area_step_pct']:+6.1f}% vs previous frame")

    # ---- CSV
    keys = ["frame", "file"] + [k for k in rows[0] if k not in ("frame", "file")]
    with open(os.path.join(OUT, "growth_measurements.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    # ---- Growth curves
    fr = [r["frame"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].plot(fr, [r["area_growth_pct"] for r in rows], "o-", label="leaf area")
    ax[0].plot(fr, [r["hull_area_growth_pct"] for r in rows], "s--", label="convex hull")
    ax[0].set(title="Area growth vs frame 1", xlabel="frame", ylabel="growth (%)"); ax[0].legend()
    ax[1].plot(fr, [r["pca_length_growth_pct"] for r in rows], "o-", label="PCA length")
    ax[1].plot(fr, [r["pca_width_growth_pct"] for r in rows], "s-", label="PCA width")
    ax[1].plot(fr, [r["diameter_growth_pct"] for r in rows], "^--", label="hull diameter")
    ax[1].set(title="Dimension growth vs frame 1", xlabel="frame", ylabel="growth (%)"); ax[1].legend()
    ax[2].plot(fr, [r["solidity"] for r in rows], "o-", label="solidity")
    ax[2].plot(fr, [r["circularity"] for r in rows], "s-", label="circularity")
    ax[2].set(title="Shape", xlabel="frame", ylabel="ratio (0–1, unitless)"); ax[2].legend() # 1 means perfect circle
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "growth_curves.png"), dpi=120)

    # ---- Registered frames with plant boundary + PCA axes
    n = len(overlays)
    cols = 5
    fig, axs = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(3 * cols, 3 * np.ceil(n / cols)))
    for a in axs.ravel():
        a.axis("off")
    for k, (img, msk) in enumerate(overlays):
        a = axs.ravel()[k]
        a.imshow(img)
        for b in boundaries(msk):
            a.plot(b[:, 1], b[:, 0], "r-", lw=1)
        a.set_title(f"frame {k+1}")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "registered_boundaries.png"), dpi=100)
    print("Saved results to", OUT)


if __name__ == "__main__":
    main()
