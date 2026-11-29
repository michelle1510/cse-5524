# cse-5524

Plant growth tracking from time-lapse images (CSE 5524 Computer Vision group project).

Given a sequence of top-down RGB frames of one *Arabidopsis* plant, the pipeline
segments the plant, registers every frame to the first one, and measures how the
plant's size and shape change over time.

## Repository layout

```
cse-5524/
├── CVPPP_pics/                  # Input frames (CVPPP dataset, ara2012 plant01, frames 01–13)
├── member2/
│   ├── registration.py          # Harris corners -> NCC matching -> RANSAC + DLT homography -> warp
│   ├── growth.py                # Placeholder segmentation + growth/shape measurements
│   └── run_pipeline.py          # End-to-end script: segment -> register -> measure -> save
└── outputs/
    ├── growth_measurements.csv  # One row of measurements per frame
    ├── growth_curves.png        # Area, dimensions and shape over time
    └── registered_boundaries.png# Registered frames with the plant boundary drawn on
```

## Setup

Python 3 with:

```bash
pip install numpy scipy scikit-image matplotlib pillow
```

No OpenCV is used. Every step (corner detection, matching, homography estimation)
is implemented with numpy/scipy/scikit-image, following the course homeworks.

## Running

From the repository root:

```bash
python3 member2/run_pipeline.py
```

The script reads every `CVPPP_pics/*_rgb.png` in sorted order, prints one line per
frame (area, RANSAC inliers / matches, registration RMSE before and after), and
writes the results to `outputs/`.

## Pipeline

1. **Segmentation** (`growth.placeholder_segment`): HSV threshold (hue 80–160°,
   saturation and value > 0.3), morphological opening, small-object removal and
   hole filling. The hue cutoff of 80° keeps the leaves (about 90–100°) and drops
   the yellower moss (about 60–75°) that grows on the soil in later frames. All
   remaining components are kept, because thin stems are often missed and leaves
   can come out disconnected.
   *This is a stand-in until Member 1's segmentation is ready.*
2. **Registration** (`registration.register`), mapping frame *k* into frame 1:
   - Harris corner detection (HW8), restricted to the **background**. The plant
     mask is dilated by 10 px and excluded, so features come from the static pot
     and tray rather than the growing leaves.
   - Patch matching by normalized cross-correlation (HW7/HW10): 15×15 patches,
     mutual best match, NCC ≥ 0.8, ratio test 0.9, max displacement 60 px.
   - Homography from normalized DLT (HW10) inside RANSAC (2000 iterations,
     2 px inlier threshold), then refit on all inliers.
   - The image and mask are warped into the frame-1 coordinate system.
3. **Measurement** (`growth.measure`), on the registered mask:
   area, bounding box, convex hull area, solidity, perimeter, circularity, PCA
   length/width/elongation/orientation (HW4), centroid, equivalent hull diameter,
   and the 7 similitude moments (HW4). Pass `px_per_mm` to also get `area_mm2`.

## Output columns (`growth_measurements.csv`)

| Column | Meaning |
|---|---|
| `frame`, `file` | Frame index (1-based) and source filename |
| `area_px` | Number of plant pixels (projected leaf area) |
| `bbox_h`, `bbox_w` | Bounding box height and width |
| `hull_area_px` | Convex hull area |
| `solidity` | `area / hull_area` |
| `perimeter_px` | Boundary length |
| `circularity` | `4π·area / perimeter²` (1 = perfect circle) |
| `pca_length`, `pca_width` | Plant extent along the major and minor principal axes (rotation invariant) |
| `elongation` | `sqrt(λ1 / λ2)` from PCA eigenvalues |
| `orientation_deg` | Angle of the major principal axis |
| `centroid_x`, `centroid_y` | Plant centroid in the frame-1 coordinate system |
| `diameter_px` | Diameter of a circle with the same area as the convex hull |
| `sim_moment_1..7` | Similitude moments (scale and translation invariant) |
| `area_growth_pct`, `hull_area_growth_pct`, `pca_length_growth_pct`, `pca_width_growth_pct`, `diameter_growth_pct` | % change relative to frame 1 (0% at frame 1, +100% = doubled) |
| `area_step_pct` | % change in leaf area since the previous frame |
| `n_matches`, `n_inliers` | NCC matches and RANSAC inliers used for registration |
| `reg_rmse_before`, `reg_rmse_after` | Inlier RMSE (px) before and after applying the homography |

## Current results (ara2012 plant01, 13 frames)

- **Registration:** inlier RMSE drops from about **6–8 px** to about **0.8–1.0 px**,
  using 22–85 inliers per frame.
- **Growth (frame 1 → frame 13):** leaf area **+216.5%** (14,455 → 45,754 px),
  convex hull area +165.4%, PCA length +89.5%, PCA width +47.3%, hull diameter +62.9%.
  Growth is reported as a percentage of frame 1, so it doesn't depend on
  image resolution or pixel calibration.

See `outputs/growth_curves.png` and `outputs/registered_boundaries.png` for the plots.

## Integrating Member 1's segmentation

Replace the calls to `placeholder_segment(rgb)` in `member2/run_pipeline.py` with
Member 1's function. It needs to take an RGB `uint8` array of shape `(H, W, 3)`
and return a boolean mask of shape `(H, W)` that is `True` on plant pixels.
Nothing else needs to change. The same mask is used both to exclude the plant
from registration features and for the measurements.
