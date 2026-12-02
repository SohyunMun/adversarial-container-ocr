"""Evaluate clean local images with YOLOv4 and a CRNN."""

import argparse
import json
from pathlib import Path

from annotations import annotation_summary, labeled_images
from evaluation import manifest_rows, ocr_summary
from recognizer import ORIGINAL_SIZE, ctc_decode, load_original_weights, load_recognizer, read_settings


def detect_boxes(net, image, classes, allowed, score_threshold, nms_threshold):
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    net.setInput(cv2.dnn.blobFromImage(image, 1 / 255.0, (608, 608), swapRB=True, crop=False))
    by_class = {kind: ([], []) for kind in sorted(allowed)}
    for output in net.forward(net.getUnconnectedOutLayersNames()):
        for detection in output:
            scores = detection[5:]
            index = int(np.argmax(scores))
            kind = classes[index] if index < len(classes) else None
            score = float(scores[index])
            if kind in by_class and score > score_threshold:
                cx, cy, w, h = detection[:4] * np.array([width, height, width, height])
                x1, y1 = max(0, int(cx - w / 2)), max(0, int(cy - h / 2))
                x2, y2 = min(width, int(cx + w / 2)), min(height, int(cy + h / 2))
                if x2 > x1 and y2 > y1:
                    boxes, confs = by_class[kind]
                    boxes.append([x1, y1, x2 - x1, y2 - y1])
                    confs.append(score)
    retained = []
    for kind, (boxes, scores) in by_class.items():
        if boxes:
            keep = cv2.dnn.NMSBoxes(boxes, scores, score_threshold, nms_threshold)
            retained.extend((kind, boxes[i], scores[i]) for i in np.asarray(keep, dtype=int).reshape(-1))
    return sorted(retained, key=lambda row: -row[2])


def detect_box(net, image, class_index, score_threshold, nms_threshold):
    names = list(range(class_index + 1))
    rows = detect_boxes(net, image, names, {class_index}, score_threshold, nms_threshold)
    return rows[0][1] if rows else None


def prepare_crop(image, box, width, height):
    import cv2
    import numpy as np

    x, y, w, h = box
    crop = image[y:y+h, x:x+w]
    if w > h:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return np.expand_dims(gray.astype(np.float32) / 255.0, axis=(0, -1))


def load_image(path):
    import cv2
    import numpy as np

    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if image is None:
        raise ValueError("Failed to decode an image.")
    return image


def load_detector(config, weights, names):
    import cv2

    for path in (config, weights, names):
        if not path.is_file():
            raise FileNotFoundError(f"YOLO file is missing: {path}")
    classes = names.read_text(encoding="utf-8-sig").split()
    if "BIC" not in classes:
        raise ValueError("YOLO class names must include BIC.")
    net = cv2.dnn.readNetFromDarknet(str(config), str(weights))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net, classes


def evaluate(args):
    import tensorflow as tf

    devices = tf.config.list_physical_devices("GPU")
    if args.device == "gpu" and not devices:
        raise ValueError("TensorFlow does not see a GPU.")
    device = "/GPU:0" if args.device != "cpu" and devices else "/CPU:0"
    if args.legacy_weights:
        width, height = ORIGINAL_SIZE
        recognize = load_original_weights(args.legacy_weights, device)
    else:
        settings = read_settings(args.recognizer_config)
        width, height = settings["width"], settings["height"]
        recognize = load_recognizer(args.saved_model, settings, device)

    net, names = load_detector(args.yolo_config, args.yolo_weights, args.yolo_names)

    def detect(image, allowed):
        return detect_boxes(net, image, names, allowed, args.score_threshold, args.nms_threshold)

    def read_crop(image, box):
        return recognize(prepare_crop(image, box, width, height))

    if args.annotations:
        labels = labeled_images(args.annotations, args.label_root or args.annotations, args.image_root)
        return annotation_summary(
            labels, load_image, lambda image: [
                (kind, box) for kind, box, _ in detect(image, {"BIC", "TYPESIZE"})
            ], read_crop, args.iou_threshold,
        )

    def predictions():
        for filename, reference in manifest_rows(args.manifest, ("image", "reference")):
            image = load_image(args.manifest.parent / filename)
            rows = detect(image, {"BIC"})
            yield reference, read_crop(image, rows[0][1]) if rows else ""

    return ocr_summary(predictions())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("yolo-config", "yolo-weights", "yolo-names"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path)
    inputs.add_argument("--annotations", type=Path)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--saved-model", type=Path)
    models.add_argument("--legacy-weights", type=Path)
    parser.add_argument("--recognizer-config", type=Path)
    parser.add_argument("--label-root", type=Path)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--nms-threshold", type=float, default=0.4)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--device", choices=("cpu", "gpu", "auto"), default="cpu")
    args = parser.parse_args()
    if args.annotations and not args.image_root:
        parser.error("--annotations requires --image-root.")
    if args.saved_model and not args.recognizer_config:
        parser.error("--saved-model requires --recognizer-config.")
    if not all(0 < value < 1 for value in (args.score_threshold, args.nms_threshold)):
        parser.error("YOLO thresholds must be between zero and one.")
    if not 0 < args.iou_threshold <= 1:
        parser.error("IoU threshold must be in (0, 1].")
    try:
        print(json.dumps(evaluate(args), indent=2))
    except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
