import importlib.util
import csv
import json
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest import mock

from annotations import annotation_summary, labeled_images, read_annotations
from recognizer import (ORIGINAL_SYMBOLS, build_crnn, ctc_minimum_timesteps, decode_original,
                        load_original_weights, load_recognizer, select_score_output)

HAS_CV = all(importlib.util.find_spec(name) for name in ("cv2", "numpy"))
HAS_TF = all(importlib.util.find_spec(name) for name in ("tensorflow", "tf_keras"))
BOX = [[0, 0], [20, 0], [20, 20], [0, 20]]


class AnnotationTests(unittest.TestCase):
    def test_relative_annotation_pairing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / "labels" / "Front", root / "images" / "Front"]
            for path in paths:
                path.mkdir(parents=True)
            label = paths[0] / "sample.json"
            label.write_text(json.dumps({"annotations": [
                {"bbox": {"classid": "BIC", "points": BOX, "text": "SYNTHETIC"}},
            ]}), encoding="utf-8")
            image = paths[1] / "sample.png"
            import cv2
            import numpy as np
            self.assertTrue(cv2.imwrite(str(image), np.zeros((24, 24, 3), dtype=np.uint8)))
            rows = list(labeled_images(paths[0], paths[0].parent, paths[1].parent))
            self.assertEqual(rows, [(image, read_annotations(label))])

    def test_annotation_report_counts_invalid_and_unavailable_inputs_separately(self):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            label_root, image_root = root / "labels", root / "images"
            label_root.mkdir()
            image_root.mkdir()
            document = {"annotations": [
                {"bbox": {"classid": "BIC", "points": BOX, "text": "ABC"}},
            ]}
            (label_root / "valid.json").write_text(json.dumps(document), encoding="utf-8")
            (label_root / "broken.json").write_text("{", encoding="utf-8")
            (label_root / "corrupt.json").write_text(json.dumps(document), encoding="utf-8")
            (label_root / "orphan.json").write_text(json.dumps(document), encoding="utf-8")
            self.assertTrue(cv2.imwrite(str(image_root / "valid.png"), np.zeros((24, 24, 3), np.uint8)))
            (image_root / "broken.png").write_text("not an image", encoding="utf-8")
            (image_root / "corrupt.png").write_text("not an image", encoding="utf-8")
            self.assertTrue(cv2.imwrite(str(image_root / "no-label.png"), np.zeros((24, 24, 3), np.uint8)))

            rows = labeled_images(label_root, label_root, image_root, strict=False)

            def load_image(path):
                if path.name == "corrupt.png":
                    raise ValueError("decode failed")
                return np.zeros((24, 24, 3), dtype=np.uint8)

            report = annotation_summary(rows, load_image, lambda _: [], lambda *_: "", .5)

            self.assertEqual(report["processing"]["images_seen"], 5)
            self.assertEqual(report["processing"]["images_in_model_metrics"], 1)
            self.assertEqual(report["processing"]["images_unscored"], 4)
            self.assertEqual(report["processing"]["image_processing_failure_samples"], 1)
            self.assertEqual(report["processing"]["invalid_annotation_samples"], 1)
            self.assertEqual(report["processing"]["evaluation_unavailable_samples"], 2)
            self.assertEqual(report["evaluation_scope"]["model_metric_annotation_denominator"], 1)
            self.assertEqual(report["recognition"]["BIC"]["deletions"], 3)


class RecognizerUtilityTests(unittest.TestCase):
    def test_ctc_alignment_accounts_for_adjacent_repeated_characters(self):
        self.assertEqual(ctc_minimum_timesteps("CLOUD"), 5)
        self.assertEqual(ctc_minimum_timesteps("BOOK"), 5)
        with self.assertRaises(ValueError):
            ctc_minimum_timesteps("")


@unittest.skipUnless(HAS_CV, "optional OpenCV runtime is not installed")
class ImagePipelineTests(unittest.TestCase):
    def test_iou_duplicate_and_miss_metrics(self):
        import numpy as np

        truth = [("BIC", BOX, "ABC"), ("TYPESIZE", BOX, "XYZ")]
        detected = [("BIC", (0, 0, 20, 20)), ("BIC", (0, 0, 20, 20))]
        report = annotation_summary(
            [("synthetic", truth)], lambda _: np.zeros((24, 24, 3)), lambda _: detected,
            lambda *_: "ABD", 0.5,
        )
        self.assertEqual(report["detection"]["tp"], 1)
        self.assertEqual(report["detection"]["fp"], 1)
        self.assertEqual(report["detection"]["fn"], 1)
        self.assertEqual(report["detection"]["precision"], 0.5)
        self.assertEqual(report["detection"]["mean_matched_iou"], 1)
        self.assertEqual(report["recognition"]["BIC"]["exact_match_rate"], 0)
        self.assertEqual(report["recognition"]["TYPESIZE"]["character_error_rate"], 1)

    def test_detector_failure_remains_a_detection_miss_and_ocr_deletion(self):
        import numpy as np

        truth = [("BIC", BOX, "ABC")]
        report = annotation_summary(
            [("broken-image", truth)],
            lambda _: np.zeros((24, 24, 3)),
            lambda _: (_ for _ in ()).throw(ValueError("detector failed")), lambda *_: "", .5,
        )
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["detection"]["fn"], 1)
        self.assertEqual(report["recognition"]["BIC"]["deletions"], 3)
        self.assertEqual(report["recognition"]["BIC"]["character_error_rate"], 1)
        self.assertEqual(report["processing"]["detection_error_samples"], 1)

    def test_corrupt_image_is_reported_outside_normal_metrics(self):
        truth = [("BIC", BOX, "ABC")]
        report = annotation_summary(
            [("broken-image", truth)],
            lambda _: (_ for _ in ()).throw(ValueError("decode failed")), lambda _: [],
            lambda *_: "", .5,
        )
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["processing"]["images_failed"], 1)
        self.assertEqual(report["detection"]["status"], "no_targets")
        self.assertEqual(report["recognition"], {})

    def test_manifest_distinguishes_unscored_images_and_detection_misses(self):
        from recognize import _manifest_evaluation

        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            manifest.write_text(
                "image,reference\nbroken.png,ABC\nmiss.png,XYZ\nhit.png,DEF\n", encoding="utf-8",
            )
            args = SimpleNamespace(manifest=manifest)

            def load(path):
                if path.name == "broken.png":
                    raise ValueError("decode failed")
                return path.name

            def detect(image, allowed):
                return [] if image == "miss.png" else [("BIC", (0, 0, 10, 5), .9)]

            with mock.patch("recognize.load_image", side_effect=load):
                report = _manifest_evaluation(args, detect, lambda image, box: "DEF")
            self.assertEqual(report["processing"]["samples_unscored"], 1)
            self.assertEqual(report["processing"]["samples_scored"], 2)
            self.assertEqual(report["processing"]["detection_failures"], 1)
            self.assertEqual(report["recognition"]["BIC"]["samples"], 2)
            self.assertEqual(report["recognition"]["BIC"]["character_error_rate"], .5)
            self.assertEqual(report["recognition_available"]["BIC"]["character_error_rate"], 0)

    def test_manifest_reports_processing_failures_without_silently_scoring_them_as_models(self):
        from recognize import _manifest_evaluation

        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            manifest.write_text(
                "image,reference\nbroken.png,ABC\nmiss.png,XYZ\ndet-error.png,GHI\n"
                "rec-error.png,JKL\nhit.png,DEF\n", encoding="utf-8",
            )
            args = SimpleNamespace(manifest=manifest)

            def load(path):
                if path.name == "broken.png":
                    raise ValueError("decode failed")
                return path.name

            def detect(image, allowed):
                if image == "det-error.png":
                    raise RuntimeError("detector failed")
                return [] if image == "miss.png" else [("BIC", (0, 0, 10, 5), .9)]

            def read_crop(image, box):
                if image == "rec-error.png":
                    raise RuntimeError("recognizer failed")
                return "DEF"

            with mock.patch("recognize.load_image", side_effect=load):
                report = _manifest_evaluation(args, detect, read_crop)

            self.assertEqual(report["processing"]["samples_seen"], 5)
            self.assertEqual(report["processing"]["samples_in_model_metrics"], 4)
            self.assertEqual(report["processing"]["samples_unscored"], 1)
            self.assertEqual(report["processing"]["detection_errors"], 1)
            self.assertEqual(report["processing"]["detection_failures"], 1)
            self.assertEqual(report["processing"]["recognition_failure_samples"], 1)
            self.assertEqual(report["processing"]["system_failure_samples"], 3)
            self.assertEqual(report["recognition"]["BIC"]["samples"], 4)
            self.assertEqual(report["recognition"]["BIC"]["deletions"], 9)

    def test_processing_summary_csv_exports_failure_scope_and_sample_statuses(self):
        from recognize import _write_processing_summary

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "processing_summary.csv"
            report = {
                "processing": {"samples_seen": 3, "samples_in_model_metrics": 2,
                               "image_processing_failure_samples": 1},
                "evaluation_scope": {"metric_denominator": 2,
                                     "image_processing_failures_excluded": 1},
                "predictions": [{"status": "completed"}, {"status": "detection_error"},
                                {"status": "image_error"}],
            }
            _write_processing_summary(path, report)
            with path.open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            exported = {(row["section"], row["metric"]): row["value"] for row in rows}
            self.assertEqual(exported[("processing", "samples_in_model_metrics")], "2")
            self.assertEqual(exported[("evaluation_scope", "metric_denominator")], "2")
            self.assertEqual(exported[("sample_status", "image_error")], "1")

    def test_crop_and_yolo_geometry(self):
        import numpy as np
        from recognize import detect_boxes, prepare_crop

        class FakeYolo:
            def setInput(self, blob):
                self.shape = blob.shape

            def getUnconnectedOutLayersNames(self):
                return ["fixture"]

            def forward(self, names):
                return [np.array([[0.45, 0.5, 0.5, 0.4, 1.0, 0.95]])]

        net, img = FakeYolo(), np.full((40, 80, 3), 127, dtype=np.uint8)
        _, box, _ = detect_boxes(net, img, ["BIC"], {"BIC"}, 0.5, 0.4)[0]
        self.assertEqual(net.shape, (1, 3, 608, 608))
        crop = prepare_crop(img, box, 75, 375)
        self.assertEqual(crop.shape, (1, 375, 75, 1))
        self.assertAlmostEqual(float(crop.mean()), 127 / 255, places=6)

    def test_yolo_output_and_roi_validation(self):
        import numpy as np
        from recognize import detect_boxes, prepare_crop

        class FakeYolo:
            def __init__(self, output):
                self.output = output

            def setInput(self, blob):
                self.shape = blob.shape

            def getUnconnectedOutLayersNames(self):
                return ["fixture"]

            def forward(self, names):
                return [self.output]

        image = np.zeros((40, 80, 3), dtype=np.uint8)
        for output in (
            np.array([[0.5, 0.5, 0.2, 0.2, 1.0]]),
            np.array([[0.5, 0.5, 0.2, 0.2, 1.0, np.nan]]),
            np.array([[0.5, 0.5, 0.2, 0.2, 1.0, 1.2]]),
        ):
            with self.assertRaises(ValueError):
                detect_boxes(FakeYolo(output), image, ["BIC"], {"BIC"}, .5, .4)
        with self.assertRaisesRegex(ValueError, "경계를 벗어나"):
            prepare_crop(image, (79, 0, 2, 10), 75, 375)

    def test_experimental_vocabulary_and_ctc(self):
        import numpy as np

        self.assertEqual(len(ORIGINAL_SYMBOLS), 38)
        self.assertEqual(ORIGINAL_SYMBOLS[0], "[UNK]")
        self.assertEqual(ORIGINAL_SYMBOLS[-1], "_")
        indices = [0, 11, 11, 37, 11, 12]
        scores = np.eye(38, dtype=np.float32)[indices][None, ...]
        self.assertEqual(decode_original(scores), ["AAB"])


@unittest.skipUnless(HAS_TF, "optional TensorFlow runtime is not installed")
class CrnnTests(unittest.TestCase):
    def test_saved_model_scores_with_tracked_variable(self):
        import numpy as np
        import tensorflow as tf

        class Fixture(tf.Module):
            def __init__(self):
                super().__init__()
                self.scores = tf.Variable([[[2.0, 0.0, 0.0]]])

            @tf.function(input_signature=[tf.TensorSpec((1, 4, 4, 1), tf.float32)])
            def predict(self, image):
                return {"scores": self.scores + tf.reduce_sum(image) * 0, "ctc_loss": tf.zeros((1, 1))}

        with tempfile.TemporaryDirectory() as directory:
            fixture = Fixture()
            tf.saved_model.save(fixture, directory, signatures={"serving_default": fixture.predict})
            recognize = load_recognizer(Path(directory), {
                "alphabet": "AB", "blank_index": 2,
            })
            self.assertEqual(recognize(np.zeros((1, 4, 4, 1), dtype=np.float32)), "A")

    def test_score_output_requires_explicit_selection_when_ambiguous(self):
        import tensorflow as tf

        outputs = {
            "scores_a": tf.TensorSpec((1, None, 3), tf.float32),
            "scores_b": tf.TensorSpec((None, None, 3), tf.float32),
            "ctc_loss": tf.TensorSpec((1, 1), tf.float32),
        }
        with self.assertRaisesRegex(ValueError, "output_key"):
            select_score_output(outputs, {"alphabet": "AB"})
        with self.assertRaisesRegex(ValueError, "문자 점수"):
            select_score_output(outputs, {"alphabet": "AB", "output_key": "ctc_loss"})
        self.assertEqual(select_score_output(outputs, {"alphabet": "AB", "output_key": "scores_b"}), "scores_b")

    def test_original_topology_and_synthetic_checkpoint(self):
        import numpy as np
        import tensorflow as tf

        with tempfile.TemporaryDirectory() as directory, tf.device("/CPU:0"):
            full, model = build_crnn()
            self.assertEqual(len(full.inputs), 4)
            self.assertEqual(tuple(model.output_shape), (None, 93, 38))
            x = np.zeros((1, 375, 75, 1), dtype=np.float32)
            baseline = model(x, training=False).numpy()
            np.testing.assert_allclose(baseline.sum(axis=-1), 1.0, rtol=1e-5)
            prefix = Path(directory) / "synthetic"
            full.save_weights(str(prefix))
            recognize = load_original_weights(prefix)
            self.assertEqual(recognize(x), decode_original(baseline)[0])


if __name__ == "__main__":
    unittest.main()
