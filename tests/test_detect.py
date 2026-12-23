import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from detect import AGE_BUCKETS, GENDER_LABELS, clip_box


ROOT = Path(__file__).resolve().parents[1]


class ClassifierTests(unittest.TestCase):
    def cli(self, arguments, folder):
        return subprocess.run(
            [sys.executable, str(ROOT / "detect.py"), *map(str, arguments)],
            cwd=folder, capture_output=True, text=True, check=False,
        )

    def test_box_clipping(self):
        self.assertEqual(clip_box((-0.1, 0.1, 1.2, 1), 100, 200), (0, 20, 100, 200))
        self.assertIsNone(clip_box((1.2, 0.5, 1.5, 0.6), 100, 200))

    def test_real_weights_and_annotated_output_outside_repo(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "annotated.png"
            run = self.cli(["--image", ROOT / "man1.jpg", "--json", "--output", output], folder)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(run.stdout)
            face = report["faces"][0]
            self.assertIn(face["age_bucket"], AGE_BUCKETS)
            self.assertIn(face["model_gender_label"], GENDER_LABELS)
            self.assertGreaterEqual(face["face_score"], 0.7)
            self.assertGreaterEqual(report["inference_ms"], 0)
            self.assertIsNotNone(cv2.imread(str(output)))

    def test_empty_and_unreadable_images(self):
        with TemporaryDirectory() as folder:
            blank = Path(folder) / "blank.png"
            cv2.imwrite(str(blank), np.zeros((100, 100, 3), dtype=np.uint8))
            run = self.cli(["--image", blank, "--json"], folder)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)["faces"], [])
            bad = self.cli(["--image", "missing.png", "--json"], folder)
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("Could not read image", bad.stderr)
