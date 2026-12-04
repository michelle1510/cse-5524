import csv
import contextlib
import io
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation

from run_segmentation import load_annotation, scores
from segmentation import plant_boundary, segment, segment_stages


class SegmentationTests(unittest.TestCase):
    def test_lighting_noise_and_boundary(self):
        image = np.full((80, 80, 3), [80, 60, 40], dtype=np.uint8)
        image[20:60, 20:60] = [50, 150, 40]
        image[4:6, 4:6] = [50, 150, 40]
        image[62:78, 62:78] = [110, 130, 40]
        for brightness in (0.5, 1.0, 1.5):
            lit = np.clip(image.astype(float) * brightness, 0, 255).astype(np.uint8)
            stages = segment_stages(lit)
            self.assertTrue(stages["raw"][4, 4])
            self.assertFalse(stages["cleaned"][4, 4])
            self.assertTrue(stages["cleaned"][40, 40])
            self.assertFalse(stages["cleaned"][0, 0])
            self.assertFalse(stages["cleaned"][70, 70])
            self.assertGreater(stages["cleaned"].sum(), 1400)
            self.assertEqual(stages["cleaned"].dtype, np.bool_)
        mask = np.zeros((5, 5), dtype=bool)
        mask[0:3, 0:3] = True
        boundary = plant_boundary(mask)
        self.assertTrue(boundary[0, 0])
        self.assertFalse(boundary[1, 1])
        self.assertFalse(boundary[4, 4])

    def test_invalid_images_and_empty_mask(self):
        with self.assertRaises(ValueError):
            segment(np.zeros((10, 10), dtype=np.uint8))
        with self.assertRaises(ValueError):
            segment(np.zeros((10, 10, 3), dtype=float))
        self.assertFalse(segment(np.zeros((10, 10, 3), dtype=np.uint8)).any())

    def test_scores_and_invalid_annotation(self):
        truth = np.array([[True, True], [False, False]])
        pred = np.array([[True, False], [True, False]])
        result = scores(pred, truth)
        self.assertEqual(result["iou"], 1 / 3)
        self.assertEqual(result["dice"], 0.5)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        empty = np.zeros((2, 2), dtype=bool)
        self.assertEqual(scores(empty, empty)["iou"], 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mask.png"
            Image.fromarray(np.full((2, 2), 128, dtype=np.uint8)).save(path)
            with self.assertRaises(ValueError):
                load_annotation(path, (2, 2))
            with self.assertRaises(ValueError):
                load_annotation(path, (3, 3))

    def test_cli_segmentation_and_evaluation(self):
        script = Path(__file__).with_name("run_segmentation.py")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.full((60, 60, 3), [80, 60, 40], dtype=np.uint8)
            image[10:50, 10:50] = [50, 150, 40]
            annotation = np.zeros((60, 60), dtype=np.uint8)
            annotation[10:50, 10:50] = 255
            Image.fromarray(image).save(root / "plant.png")
            Image.fromarray(annotation).save(root / "truth.png")
            (root / "manifest.csv").write_text(
                "image,mask,lighting\nplant.png,truth.png,normal\n"
                "plant.png,truth.png,dim\n", encoding="utf-8"
            )
            out = root / "output"
            subprocess.run(
                [sys.executable, str(script), "segment", str(root / "plant.png"),
                 "--output-dir", str(out)], check=True, capture_output=True, text=True
            )
            self.assertTrue((out / "plant_mask.png").exists())
            self.assertTrue((out / "plant_boundary.png").exists())
            self.assertTrue((out / "plant_overlay.png").exists())
            subprocess.run(
                [sys.executable, str(script), "evaluate", str(root / "manifest.csv"),
                 "--output-dir", str(out)], check=True, capture_output=True, text=True
            )
            with (out / "evaluation.csv").open(newline="") as file:
                results = list(csv.DictReader(file))
            self.assertEqual(len(results), 6)
            self.assertEqual({row["stage"] for row in results}, {"raw", "filtered", "cleaned"})
            with (out / "lighting_summary.csv").open(newline="") as file:
                summary = list(csv.DictReader(file))
            self.assertEqual(len(summary), 6)
            self.assertEqual({row["lighting"] for row in summary}, {"normal", "dim"})

    def test_member2_pipeline_uses_segmentation(self):
        root = Path(__file__).resolve().parent.parent
        frames = sorted((root / "CVPPP_pics").glob("*_rgb.png"))[:2]
        self.assertEqual(len(frames), 2)
        with Image.open(frames[0]) as image:
            ref_mask = segment(np.asarray(image.convert("RGB")))

        pipeline = runpy.run_path(str(root / "member2" / "run_pipeline.py"))
        main = pipeline["main"]
        namespace = main.__globals__
        register = namespace["register"]
        backgrounds = []

        def checked_register(ref_gray, gray, background):
            backgrounds.append(background.copy())
            return register(ref_gray, gray, background)

        with tempfile.TemporaryDirectory() as directory:
            namespace["FRAMES"] = [str(path) for path in frames]
            namespace["OUT"] = directory
            namespace["register"] = checked_register
            with contextlib.redirect_stdout(io.StringIO()):
                main()
            with (Path(directory) / "growth_measurements.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            self.assertEqual(int(rows[0]["area_px"]), int(ref_mask.sum()))
            self.assertEqual(len(backgrounds), 1)
            np.testing.assert_array_equal(backgrounds[0], ~binary_dilation(ref_mask, iterations=10))
            self.assertTrue((Path(directory) / "growth_curves.png").exists())
            self.assertTrue((Path(directory) / "registered_boundaries.png").exists())


if __name__ == "__main__":
    unittest.main()
