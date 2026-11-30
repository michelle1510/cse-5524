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
│   ├── registration.py          # Harris corners -> NCC template search -> DLT homography -> warp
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

## Running

From the repository root:

```bash
python3 member2/run_pipeline.py
```

The script reads every `CVPPP_pics/*_rgb.png` in sorted order, prints one line per
frame (area, number of matches, registration RMSE before and after), and writes
the results to `outputs/`. It takes about 45 seconds.

## Pipeline

1. **Segmentation** (`growth.placeholder_segment`): keep pixels with G − R > 35,
   then label connected components and drop those under 200 px. Leaves have
   G − R of about 30–80, the yellow moss that grows on the soil in later frames
   has G ≈ R, and the soil, pot and tray are red/brown (G − R < 0). All remaining
   components are kept, because thin stems are often missed and leaves can come
   out disconnected.
   *This is a stand-in until Member 1's segmentation is ready.*
2. **Registration** (`registration.register`), mapping frame *k* into frame 1:
   - Harris corners on frame 1, restricted to the **background**. The plant
     mask is dilated by 10 px and excluded, so features come from the static pot
     and tray rather than the growing leaves. The 300 strongest are used.
   - For each corner, the 31×31 patch around it in frame 1 is searched for in
     frame *k* by normalized cross-correlation (NCC), within ±30 px of the same
     position. Matches with NCC ≥ 0.85 are kept.
   - A homography is fit to all matches with the normalized DLT.
   - The image and mask are warped into frame 1 by projecting every pixel of
     frame *k* with H and rounding to the nearest pixel. Because the frames
     differ by only a few pixels of shift, this leaves almost no empty pixels
     (at most ~0.1% of the image).
3. **Measurement** (`growth.measure`), on the registered mask:
   area, bounding box, convex area, centroid, the 7 similitude moments, and
   PCA length/width/orientation.
   Pass `px_per_mm` to also get `area_mm2`.

## Output columns (`growth_measurements.csv`)

| Column | Meaning |
|---|---|
| `frame`, `file` | Frame index (1-based) and source filename |
| `area_px` | Number of plant pixels (projected leaf area) |
| `bbox_h`, `bbox_w` | Bounding box height and width |
| `convex_area_px` | Area of the convex hull around the plant (`regionprops`) |
| `centroid_x`, `centroid_y` | Plant centroid in the frame-1 coordinate system |
| `pca_length`, `pca_width` | Plant extent along the major and minor principal axes (rotation invariant) |
| `orientation_deg` | Angle of the major principal axis |
| `sim_moment_1..7` | Similitude moments η02, η03, η11, η12, η20, η21, η30 (scale and translation invariant) |
| `area_growth_pct`, `convex_area_growth_pct`, `pca_length_growth_pct`, `pca_width_growth_pct` | % change relative to frame 1 (0% at frame 1, +100% = doubled) |
| `area_step_pct` | % change in leaf area since the previous frame |
| `n_matches` | NCC matches used to fit the homography |
| `reg_rmse_before`, `reg_rmse_after` | RMSE (px) of the matched points before and after applying the homography |

## Current results (ara2012 plant01, 13 frames)

- **Registration:** match RMSE drops from about **6–8 px** to about **0.5–0.8 px**,
  using 15–193 matches per frame.
- **Growth (frame 1 → frame 13):** leaf area **+188.5%** (15,463 → 44,605 px),
  convex area +168.0%, PCA length +88.3%, PCA width +45.4%.
  Growth is reported as a percentage of frame 1, so it doesn't depend on
  image resolution or pixel calibration.

See `outputs/growth_curves.png` and `outputs/registered_boundaries.png` for the plots.

## Integrating Member 1's segmentation

Replace the calls to `placeholder_segment(rgb)` in `member2/run_pipeline.py` with
Member 1's function. It needs to take an RGB `uint8` array of shape `(H, W, 3)`
and return a boolean mask of shape `(H, W)` that is `True` on plant pixels.
Nothing else needs to change. The same mask is used both to exclude the plant
from registration features and for the measurements.
