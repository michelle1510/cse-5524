"""Create plant masks and evaluate them against manual annotations."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from segmentation import plant_boundary, segment_stages


def load_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def load_annotation(path, shape):
    with Image.open(path) as image:
        annotation = np.asarray(image)
    if annotation.ndim != 2 or annotation.shape != shape:
        raise ValueError(f"{path}: annotation must be a single-channel image of shape {shape}")
    if not np.isin(annotation, [0, 1, 255]).all():
        raise ValueError(f"{path}: annotation must contain only 0 and 1 or 255")
    return annotation != 0


def scores(predicted, truth):
    if predicted.shape != truth.shape:
        raise ValueError("prediction and annotation dimensions do not match")
    tp = int(np.count_nonzero(predicted & truth))
    fp = int(np.count_nonzero(predicted & ~truth))
    fn = int(np.count_nonzero(~predicted & truth))
    return {
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "false_positive_pixels": fp,
        "false_negative_pixels": fn,
    }


def save_segmentation(image_path, output_dir, threshold):
    rgb = load_rgb(image_path)
    mask = segment_stages(rgb, threshold=threshold)["cleaned"]
    boundary = plant_boundary(mask)
    overlay = rgb.copy()
    overlay[boundary] = [255, 0, 0]
    output_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(output_dir / f"{image_path.stem}_mask.png")
    Image.fromarray(boundary.astype(np.uint8) * 255).save(output_dir / f"{image_path.stem}_boundary.png")
    Image.fromarray(overlay).save(output_dir / f"{image_path.stem}_overlay.png")
    print(f"{image_path}: {mask.sum()} plant pixels; saved to {output_dir}")


def evaluate(manifest, output_dir, threshold):
    rows = []
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"image", "mask", "lighting"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("manifest must have image, mask, and lighting columns")
        for line, entry in enumerate(reader, start=2):
            if any(not entry.get(key, "").strip() for key in required):
                raise ValueError(f"{manifest}:{line}: image, mask, and lighting are required")
            image_path = manifest.parent / entry["image"].strip()
            mask_path = manifest.parent / entry["mask"].strip()
            rgb = load_rgb(image_path)
            truth = load_annotation(mask_path, rgb.shape[:2])
            for stage, predicted in segment_stages(rgb, threshold=threshold).items():
                rows.append({
                    "image": entry["image"].strip(),
                    "mask": entry["mask"].strip(),
                    "lighting": entry["lighting"].strip(),
                    "stage": stage,
                    **scores(predicted, truth),
                })
    if not rows:
        raise ValueError("manifest contains no images")

    groups = defaultdict(list)
    for row in rows:
        groups[(row["lighting"], row["stage"])].append(row)
    metric_names = list(scores(np.zeros((1, 1), dtype=bool), np.zeros((1, 1), dtype=bool)))
    summary = []
    for (lighting, stage), group in sorted(groups.items()):
        summary.append({
            "lighting": lighting,
            "stage": stage,
            "images": len(group),
            **{name: sum(row[name] for row in group) / len(group) for name in metric_names},
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, records in (("evaluation.csv", rows), ("lighting_summary.csv", summary)):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    for row in summary:
        print(f"{row['lighting']} / {row['stage']}: "
              f"n={row['images']} IoU={row['iou']:.3f} Dice={row['dice']:.3f}")
    print(f"Saved evaluation to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    segment_parser = commands.add_parser("segment", help="save a mask and boundary for one image")
    segment_parser.add_argument("image", type=Path)
    segment_parser.add_argument("--output-dir", type=Path, required=True)
    segment_parser.add_argument("--threshold", type=float, default=0.16)
    evaluation_parser = commands.add_parser("evaluate", help="compare masks with annotations")
    evaluation_parser.add_argument("manifest", type=Path)
    evaluation_parser.add_argument("--output-dir", type=Path, required=True)
    evaluation_parser.add_argument("--threshold", type=float, default=0.16)
    args = parser.parse_args()
    if args.command == "segment":
        save_segmentation(args.image, args.output_dir, args.threshold)
    else:
        evaluate(args.manifest, args.output_dir, args.threshold)


if __name__ == "__main__":
    main()
