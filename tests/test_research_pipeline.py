import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from annotations import annotation_summary, labeled_images, read_annotations
from recognizer import ORIGINAL_SYMBOLS, build_crnn, decode_original, load_original_weights, load_recognizer, select_score_output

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
            image.touch()
            rows = list(labeled_images(paths[0], paths[0].parent, paths[1].parent))
            self.assertEqual(rows, [(image, read_annotations(label))])


@unittest.skipUnless(HAS_CV, "optional OpenCV runtime is not installed")
class ImagePipelineTests(unittest.TestCase):
    def test_iou_duplicate_and_miss_metrics(self):
        truth = [("BIC", BOX, "ABC"), ("TYPESIZE", BOX, "XYZ")]
        detected = [("BIC", (0, 0, 20, 20)), ("BIC", (0, 0, 20, 20))]
        report = annotation_summary(
            [("synthetic", truth)], lambda _: None, lambda _: detected, lambda *_: "ABD", 0.5,
        )
        self.assertEqual(report["detection"]["tp"], 1)
        self.assertEqual(report["detection"]["fp"], 1)
        self.assertEqual(report["detection"]["fn"], 1)
        self.assertEqual(report["detection"]["precision"], 0.5)
        self.assertEqual(report["detection"]["mean_matched_iou"], 1)
        self.assertEqual(report["recognition"]["BIC"]["exact_match_rate"], 0)
        self.assertEqual(report["recognition"]["TYPESIZE"]["character_error_rate"], 1)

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
