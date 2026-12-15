import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from prepare_dataset import validate_dataset, write_report


BOX = [[2, 2], [18, 2], [18, 14], [2, 14]]


def write_image(path, pixels=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = pixels if pixels is not None else np.zeros((20, 24, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(path.suffix, pixels)
    if not ok:
        raise AssertionError("OpenCV could not encode the test image.")
    path.write_bytes(encoded.tobytes())


def write_label(path, annotations):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"annotations": annotations}), encoding="utf-8")


def annotation(kind="BIC", points=None, text="ABC"):
    return {"bbox": {"classid": kind, "points": points or BOX, "text": text}}


class DatasetValidationTests(unittest.TestCase):
    def test_uppercase_image_extension_and_valid_label_are_counted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, labels = root / "images", root / "labels"
            write_image(images / "nested" / "sample.PnG")
            write_label(labels / "nested" / "sample.json", [annotation()])
            report = validate_dataset(images, labels, data_kind="approved_local_data")
            self.assertEqual(report["status"], "valid")
            self.assertEqual(report["summary"]["images_valid"], 1)
            self.assertEqual(report["summary"]["paired_samples"], 1)
            self.assertEqual(report["class_summary"]["BIC"]["regions"], 1)
            self.assertEqual(report["class_summary"]["BIC"]["mean_text_length"], 3)

    def test_invalid_polygon_is_reported_and_excluded_from_aggregate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, labels = root / "images", root / "labels"
            write_image(images / "sample.png")
            bowtie = [[2, 2], [18, 14], [18, 2], [2, 14]]
            write_label(labels / "sample.json", [annotation(points=bowtie)])
            report = validate_dataset(images, labels)
            self.assertEqual(report["status"], "invalid")
            self.assertEqual(report["summary"]["annotations_valid"], 0)
            self.assertIn("polygon_self_intersects_or_has_invalid_order",
                          {item["code"] for item in report["errors"]})

    def test_corrupt_image_and_malformed_json_are_not_treated_as_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, labels = root / "images", root / "labels"
            (images / "sample.jpg").parent.mkdir(parents=True)
            (images / "sample.jpg").write_bytes(b"not an image")
            (labels / "sample.json").parent.mkdir(parents=True)
            (labels / "sample.json").write_text("{bad json", encoding="utf-8")
            report = validate_dataset(images, labels)
            codes = {item["code"] for item in report["errors"]}
            self.assertIn("image_decode_failed", codes)
            self.assertIn("annotation_json_invalid", codes)
            self.assertEqual(report["summary"]["images_valid"], 0)
            self.assertEqual(report["summary"]["annotations_valid"], 0)

    def test_manifest_duplicate_and_split_overlap_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_image(root / "sample.png")
            manifest = root / "manifest.csv"
            manifest.write_text(
                "image,reference,split\nsample.png,ALPHA,train\nsample.png,BETA,test\n",
                encoding="utf-8",
            )
            report = validate_dataset(manifest=manifest)
            codes = {item["code"] for item in report["errors"]}
            self.assertIn("duplicate_manifest_sample", codes)
            self.assertIn("split_overlap", codes)
            self.assertEqual(report["summary"]["images_total"], 2)

    def test_report_files_are_unique_and_include_errors_and_warnings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, labels = root / "images", root / "labels"
            write_image(images / "sample.png")
            write_label(labels / "sample.json", [annotation("OTHER")])
            report = validate_dataset(images, labels)
            self.assertEqual(report["status"], "valid")
            self.assertEqual(report["summary"]["unsupported_annotations"], 1)
            output_root = root / "reports"
            first = write_report(report, output_root)
            second = write_report(report, output_root)
            self.assertNotEqual(first, second)
            self.assertTrue((first / "validation_warnings.csv").is_file())
            self.assertTrue((first / "validation_report.json").is_file())
            loaded = json.loads((first / "validation_report.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["data_kind"], "approved_local_data")

    def test_invalid_data_kind_and_conflicting_input_modes_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, manifest = root / "images", root / "manifest.csv"
            images.mkdir()
            manifest.write_text("image,reference\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_dataset(image_root=images, data_kind="unknown")
            with self.assertRaisesRegex(ValueError, "한 번에 하나"):
                validate_dataset(image_root=images, manifest=manifest)


if __name__ == "__main__":
    unittest.main()
