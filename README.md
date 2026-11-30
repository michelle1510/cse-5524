# cse-5524

Plant growth tracking from time-lapse images (CSE 5524 Computer Vision group project).

Given a sequence of top-down RGB frames of one *Arabidopsis* plant, the pipeline
segments the plant, registers every frame to the first one, and measures how the
plant's size and shape change over time.

## Repository layout

```
cse-5524/
├── CVPPP_pics/                  # Input frames (CVPPP dataset, ara2012 plant01, frames 01–13)
├── member1/
│   ├── segmentation.py          # Plant segmentation and boundary extraction
│   ├── run_segmentation.py      # Standalone segmentation and annotation evaluation
│   └── test_segmentation.py     # Segmentation and pipeline integration tests
├── member2/
│   ├── registration.py          # Harris corners -> NCC template search -> DLT homography -> warp
│   ├── growth.py                # Growth/shape measurements (and old placeholder segmenter)
│   └── run_pipeline.py          # End-to-end script: segment -> register -> measure -> save
└── outputs/
    ├── growth_measurements.csv  # One row of measurements per frame
    ├── growth_curves.png        # Area, dimensions and shape over time
    └── registered_boundaries.png# Registered frames with the plant boundary drawn on
```

## Setup

Create and activate a Python 3 virtual environment, then install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install numpy scipy scikit-image matplotlib pillow
```

If `venv` already exists, activate it rather than recreating it.

## Running

From the repository root:

```bash
python member2/run_pipeline.py
```

The script reads every `CVPPP_pics/*_rgb.png` in sorted order, prints one line per
frame (area, number of matches, registration RMSE before and after), and writes
the results to `outputs/`, overwriting files with the same names. It takes
about 45 seconds.

## Pipeline

1. **Segmentation** (`member1.segmentation.segment`): 
  - apply Gaussian smoothing,
    threshold normalized green-minus-red color, 
    remove small connected components, 
    fill small enclosed holes. 
  Separate leaves are retained rather than keeping only the largest component--each frame's mask is warped and used for growth measurements and boundary plots.
  - The normalized threshold reduces sensitivity to uniform lighting changes.
   Its default of 0.16 was chosen by visually inspecting the first and last
   supplied frames, NOT validated against annotations. 
  - Green backgrounds, non-green plants, strong shadows, and clipped highlights may cause errors.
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

## Previous results using the placeholder segmenter (ara2012 plant01, 13 frames)

These are historical results from the old placeholder, not the current
segmentation. Re-run the pipeline for current measurements.

- **Registration:** match RMSE drops from about **6–8 px** to about **0.5–0.8 px**,
  using 15–193 matches per frame.
- **Growth (frame 1 → frame 13):** leaf area **+188.5%** (15,463 → 44,605 px),
  convex area +168.0%, PCA length +88.3%, PCA width +45.4%.
  Growth is reported as a percentage of frame 1, so it doesn't depend on
  image resolution or pixel calibration.

See `outputs/growth_curves.png` and `outputs/registered_boundaries.png` for the plots.

## Standalone segmentation

From the repository root with the virtual environment active:

```bash
python member1/run_segmentation.py segment CVPPP_pics/ara2012_plant01_frame01_rgb.png --output-dir member1/results
```

This saves a binary mask (white plant, black background), a binary inner
boundary, and a red boundary overlay. `plant_boundary(mask)` in
`member1/segmentation.py` also returns a boolean boundary mask.
The segmentation and evaluation commands accept `--threshold` to adjust the
normalized color threshold; the integrated pipeline uses the default. Use
held-out annotated images when comparing thresholds to avoid overstating accuracy.

## Evaluating against manual annotations

Create a single-channel PNG mask for each test image with plant pixels white
(255 or 1) and background black (0), at the original image dimensions. Use
manually annotated masks, not masks generated by this segmenter. Create a CSV
manifest, for example `member1/manifest.csv`:

```csv
image,mask,lighting
../CVPPP_pics/ara2012_plant01_frame01_rgb.png,annotations/frame01.png,normal
../CVPPP_pics/ara2012_plant01_frame02_rgb.png,annotations/frame02.png,dim
```

Paths are relative to the manifest. Label lighting according to the actual
capture conditions; collect images and annotations across the conditions you
want to compare. Run:

```bash
python member1/run_segmentation.py evaluate member1/manifest.csv --output-dir member1/evaluation
```

`evaluation.csv` reports per-image IoU, Dice, precision, recall, and false
positive/negative pixel counts for the raw threshold, Gaussian-filtered
threshold, and final cleaned mask. `lighting_summary.csv` reports the
unweighted per-image mean for each stage and lighting label. Compare stages to
see whether filtering and noise removal improve agreement; fewer false
positives alone does not establish better segmentation if plant pixels are
also lost. For empty masks, IoU and Dice are 1 when both are empty; precision
or recall is 1 when its denominator is zero. No accuracy claim can be made
until real manual annotations are evaluated.

Run segmentation and integration tests with:

```bash
python -m unittest discover -s member1 -p 'test_*.py' -v
```
