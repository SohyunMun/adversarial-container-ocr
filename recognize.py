"""Evaluate clean local images with YOLOv4 and a CRNN SavedModel."""

import argparse
import json
from pathlib import Path

from evaluation import manifest_rows, ocr_summary


def ctc_decode(indices, alphabet, blank_index):
    if not 0 <= blank_index <= len(alphabet):
        raise ValueError("The CTC blank index is outside the output alphabet.")
    symbols = list(alphabet)
    symbols.insert(blank_index, "")
    prior = None
    result = []
    for index in indices:
        if not 0 <= index < len(symbols):
            raise ValueError("Class index is outside the supplied CTC alphabet.")
        if index != prior:
            result.append(symbols[index])
        prior = index
    return "".join(result)


def detect_box(net, image, class_index, score_threshold, nms_threshold):
    import cv2
    import numpy as np

    height, width = image.shape[:2]
    net.setInput(cv2.dnn.blobFromImage(image, 0.00392, (608, 608), swapRB=True, crop=False))
    boxes, scores = [], []
    for output in net.forward(net.getUnconnectedOutLayersNames()):
        for detection in output:
            classes = detection[5:]
            best_class = int(np.argmax(classes))
            score = float(classes[best_class])
            if best_class == class_index and score > score_threshold:
                cx, cy, w, h = detection[:4] * np.array([width, height, width, height])
                x1, y1 = max(0, int(cx - w / 2)), max(0, int(cy - h / 2))
                x2, y2 = min(width, int(cx + w / 2)), min(height, int(cy + h / 2))
                if x2 > x1 and y2 > y1:
                    boxes.append([x1, y1, x2 - x1, y2 - y1])
                    scores.append(score)
    if not boxes:
        return None
    keep = np.asarray(cv2.dnn.NMSBoxes(boxes, scores, score_threshold, nms_threshold)).reshape(-1)
    if not keep.size:
        return None
    return boxes[max(keep, key=lambda index: scores[index])]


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


def load_recognizer(path, settings):
    import tensorflow as tf

    if not (path / "saved_model.pb").is_file():
        raise FileNotFoundError(f"SavedModel file missing in {path}")
    with tf.device("/CPU:0"):
        model = tf.saved_model.load(str(path))
    signature_name = settings.get("signature", "serving_default")
    if signature_name not in model.signatures:
        raise ValueError(f"SavedModel signature not found: {signature_name}")
    signature = model.signatures[signature_name]
    inputs = signature.structured_input_signature[1]
    image_key = settings.get("image_key", "image")
    label_key = settings.get("label_key", "label")
    output_key = settings.get("output_key", "ctc_loss")
    if image_key not in inputs or set(inputs) - {image_key, label_key}:
        raise ValueError("SavedModel input signature does not match the configured image and label keys.")

    def recognize(crop):
        import numpy as np

        kwargs = {image_key: tf.convert_to_tensor(crop, dtype=inputs[image_key].dtype)}
        if label_key in inputs:
            kwargs[label_key] = tf.zeros((1, settings["max_label_length"]), dtype=inputs[label_key].dtype)
        with tf.device("/CPU:0"):
            outputs = signature(**kwargs)
        if output_key not in outputs:
            raise ValueError(f"SavedModel lacks output {output_key!r}.")
        logits = outputs[output_key].numpy()
        if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[2] != len(settings["alphabet"]) + 1:
            raise ValueError("Expected batch-one CTC scores with one blank class and the configured alphabet.")
        return ctc_decode(np.argmax(logits[0], axis=-1), settings["alphabet"], settings["blank_index"])

    return recognize


def evaluate(args):
    import cv2

    settings = json.loads(args.recognizer_config.read_text(encoding="utf-8"))
    for key in ("width", "height", "blank_index", "alphabet"):
        if key not in settings:
            raise ValueError(f"Missing recognizer configuration key: {key}")
    if any(type(settings[key]) is not int or settings[key] < 1 for key in ("width", "height")):
        raise ValueError("Recognizer dimensions must be positive integers.")
    alphabet = settings["alphabet"]
    if not isinstance(alphabet, str) or not alphabet or len(set(alphabet)) != len(alphabet):
        raise ValueError("Supply a nonempty alphabet of unique characters in training order.")
    if type(settings["blank_index"]) is not int or not 0 <= settings["blank_index"] <= len(alphabet):
        raise ValueError("The CTC blank index is outside the output alphabet.")
    for path in (args.yolo_config, args.yolo_weights, args.yolo_names):
        if not path.is_file():
            raise FileNotFoundError(f"YOLO file is missing: {path}")
    class_names = args.yolo_names.read_text(encoding="utf-8").split()
    if "BIC" not in class_names:
        raise ValueError("YOLO class names must include BIC.")
    class_index = class_names.index("BIC")
    net = cv2.dnn.readNetFromDarknet(str(args.yolo_config), str(args.yolo_weights))
    recognize = load_recognizer(args.saved_model, settings)

    def predictions():
        for filename, reference in manifest_rows(args.manifest, ("image", "reference")):
            path = args.manifest.parent / filename
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError("Failed to load an image from the manifest.")
            box = detect_box(net, image, class_index, args.score_threshold, args.nms_threshold)
            prediction = "" if box is None else recognize(prepare_crop(image, box, settings["width"], settings["height"]))
            yield reference, prediction

    return ocr_summary(predictions())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("manifest", "yolo-config", "yolo-weights", "yolo-names", "saved-model", "recognizer-config"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--nms-threshold", type=float, default=0.4)
    args = parser.parse_args()
    if not all(0 < value < 1 for value in (args.score_threshold, args.nms_threshold)):
        parser.error("YOLO thresholds must be between zero and one.")
    try:
        print(json.dumps(evaluate(args), indent=2))
    except (ValueError, TypeError, KeyError, OSError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
