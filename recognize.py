"""YOLOv4와 CRNN으로 로컬 이미지를 추론하고 평가 결과를 저장합니다."""

import argparse
import csv
import json
import platform
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from annotations import annotation_summary, labeled_images
from evaluation import manifest_rows, ocr_summary
from recognizer import CRNN_INPUT_SIZE, ctc_decode, load_crnn_weights, load_recognizer, read_settings


def detect_boxes(net, image, classes, allowed, score_threshold, nms_threshold):
    import cv2
    import numpy as np

    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("YOLO 입력은 BGR 3채널 영상이어야 합니다.")
    if len(classes) != len(set(classes)) or any(not name.strip() for name in classes):
        raise ValueError("YOLO class names must be nonempty and unique.")
    unsupported = set(allowed) - set(classes)
    if unsupported:
        raise ValueError(f"YOLO 설정에 평가 대상 클래스가 없습니다: {', '.join(sorted(unsupported))}")
    if not 0 < score_threshold < 1 or not 0 < nms_threshold < 1:
        raise ValueError("YOLO score and NMS thresholds must be in (0, 1).")

    height, width = image.shape[:2]
    net.setInput(cv2.dnn.blobFromImage(image, 1 / 255.0, (608, 608), swapRB=True, crop=False))
    raw_outputs = net.forward(net.getUnconnectedOutLayersNames())
    by_class = {kind: ([], []) for kind in sorted(allowed)}
    for raw in raw_outputs:
        output = np.asarray(raw)
        if output.ndim < 2 or output.shape[-1] != len(classes) + 5:
            raise ValueError(f"YOLO output must have {len(classes) + 5} fields per detection.")
        for detection in output.reshape(-1, output.shape[-1]):
            if not np.isfinite(detection).all():
                raise ValueError("YOLO output contains NaN or infinite values.")
            scores = detection[5:]
            index = int(np.argmax(scores))
            kind = classes[index]
            score = float(scores[index])  # OpenCV Darknet 출력의 detection[5:] 클래스 점수
            cx, cy, box_w, box_h = map(float, detection[:4])
            if not all(np.isfinite(value) for value in (cx, cy, box_w, box_h, score)):
                raise ValueError("YOLO box coordinates and class score must be finite.")
            if score < 0 or score > 1:
                raise ValueError("YOLO class score must be within [0, 1].")
            if kind not in by_class or score <= score_threshold or box_w <= 0 or box_h <= 0:
                continue
            x1 = max(0, min(width, int((cx - box_w / 2) * width)))
            y1 = max(0, min(height, int((cy - box_h / 2) * height)))
            x2 = max(0, min(width, int((cx + box_w / 2) * width)))
            y2 = max(0, min(height, int((cy + box_h / 2) * height)))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes, confs = by_class[kind]
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            confs.append(score)
    retained = []
    for kind, (boxes, scores) in by_class.items():
        if boxes:
            keep = cv2.dnn.NMSBoxes(boxes, scores, score_threshold, nms_threshold)
            indices = np.asarray(keep, dtype=int).reshape(-1) if keep is not None else []
            retained.extend((kind, boxes[int(i)], scores[int(i)]) for i in indices)
    return sorted(retained, key=lambda row: (-row[2], row[0], row[1]))


def detect_box(net, image, class_index, score_threshold, nms_threshold):
    names = list(range(class_index + 1))
    rows = detect_boxes(net, image, names, {class_index}, score_threshold, nms_threshold)
    return rows[0][1] if rows else None


def prepare_crop(image, box, width, height):
    import cv2
    import numpy as np

    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("ROI 전처리에는 BGR 3채널 영상이 필요합니다.")
    if len(box) != 4 or any(type(value) is not int for value in box):
        raise ValueError("ROI 좌표는 정수 (x, y, width, height)여야 합니다.")
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError("CRNN 입력 너비와 높이는 양의 정수여야 합니다.")
    x, y, box_w, box_h = box
    image_h, image_w = image.shape[:2]
    if x < 0 or y < 0 or box_w <= 0 or box_h <= 0 or x + box_w > image_w or y + box_h > image_h:
        raise ValueError("ROI가 영상 경계를 벗어나거나 비어 있습니다.")
    crop = image[y:y + box_h, x:x + box_w]
    if crop.size == 0:
        raise ValueError("ROI가 비어 있습니다.")
    if box_w > box_h:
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
        raise ValueError("이미지를 디코딩할 수 없습니다.")
    return image


def load_detector(config, weights, names, required_classes=("BIC",)):
    import cv2

    for path in (config, weights, names):
        if not path.is_file():
            raise FileNotFoundError(f"YOLO file is missing: {path}")
    classes = [line.strip() for line in names.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not classes or len(classes) != len(set(classes)):
        raise ValueError("YOLO class names must be nonempty and unique.")
    missing = set(required_classes) - set(classes)
    if missing:
        raise ValueError(f"YOLO class names do not support required classes: {', '.join(sorted(missing))}")
    net = cv2.dnn.readNetFromDarknet(str(config), str(weights))
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    return net, classes


def _image_files(source):
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    source = Path(source)
    if source.is_file():
        return [source] if source.suffix.lower() in supported else []
    if not source.is_dir():
        raise FileNotFoundError(f"Image path does not exist: {source}")
    return sorted((p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in supported),
                  key=lambda p: p.as_posix().casefold())


def _resolve_models(args, device):
    import tensorflow as tf

    if args.crnn_weights:
        width, height = CRNN_INPUT_SIZE
        recognize = load_crnn_weights(args.crnn_weights, device)
        model_kind = "crnn_tensorflow_checkpoint"
        config_path = None
    else:
        settings = read_settings(args.recognizer_config)
        width, height = settings["width"], settings["height"]
        recognize = load_recognizer(args.saved_model, settings, device)
        model_kind = "crnn_saved_model"
        config_path = args.recognizer_config
    required = ("BIC",) if args.manifest else ("BIC", "TYPESIZE")
    net, names = load_detector(args.yolo_config, args.yolo_weights, args.yolo_names, required)
    return tf, width, height, recognize, model_kind, config_path, net, names


def _manifest_evaluation(args, detect, read_crop):
    records, pairs, available_pairs, errors = [], [], [], []
    for filename, reference in manifest_rows(args.manifest, ("image", "reference")):
        image_path = args.manifest.parent / filename
        record = {"sample_id": filename, "status": "completed", "detections": [], "prediction": ""}
        try:
            image = load_image(image_path)
        except Exception as error:
            record["status"] = "image_error"
            record["error"] = str(error)
            errors.append({"sample_id": filename, "status": record["status"], "error": str(error)})
            records.append(record)
            continue
        try:
            detections = detect(image, {"BIC"})
            record["detections"] = [{"class": kind, "box": box, "score": score}
                                     for kind, box, score in detections]
        except Exception as error:
            record["status"] = "detection_error"
            record["error"] = str(error)
            errors.append({"sample_id": filename, "status": record["status"], "error": str(error)})
            pairs.append((reference, ""))
            records.append(record)
            continue
        if detections:
            try:
                record["prediction"] = read_crop(image, detections[0][1])
                if not isinstance(record["prediction"], str):
                    raise TypeError("Recognizer output must be a string.")
                available_pairs.append((reference, record["prediction"]))
            except Exception as error:
                record["status"] = "recognition_error"
                record["error"] = str(error)
                errors.append({"sample_id": filename, "status": record["status"], "error": str(error)})
        else:
            record["status"] = "detection_failed"
        pairs.append((reference, record["prediction"]))
        records.append(record)
    overall = ocr_summary(pairs)
    detected = ocr_summary(available_pairs)
    status_counts = Counter(record["status"] for record in records)
    system_failure_samples = sum(
        record["status"] in ("image_error", "detection_error", "recognition_error")
        for record in records
    )
    detection_errors = status_counts["detection_error"]
    detection_misses = status_counts["detection_failed"]
    recognition_errors = status_counts["recognition_error"]
    report = dict(overall)
    report.update(status="no_samples" if not records else "partial" if errors else "completed",
                  processing={"samples_seen": len(records),
                              "samples_scored": len(pairs),
                              "samples_in_model_metrics": len(pairs),
                              "samples_unscored": sum(r["status"] == "image_error" for r in records),
                              "image_processing_failure_samples": status_counts["image_error"],
                              "evaluation_unavailable_samples": status_counts["image_error"],
                              "samples_failed": (status_counts["image_error"] + detection_errors + recognition_errors),
                              "system_failure_samples": system_failure_samples,
                              "normal_model_run_samples": status_counts["completed"] + detection_misses,
                              "detection_errors": detection_errors,
                              "detection_failures": detection_misses,
                              "recognition_failure_samples": recognition_errors},
                  evaluation_scope={"metric_denominator": len(pairs),
                                    "image_processing_failures_excluded": status_counts["image_error"],
                                    "detector_errors_counted_as_empty_predictions": True,
                                    "detection_misses_counted_as_empty_predictions": True,
                                    "recognition_errors_counted_as_empty_predictions": True,
                                    "recognition_available_is_conditional_on_detection_and_successful_recognition": True},
                  predictions=records, errors=errors,
                  recognition={"BIC": overall}, recognition_available={"BIC": detected})
    return report


def _image_inference(args, detect, read_crop):
    records, errors = [], []
    for path in _image_files(args.images):
        record = {"sample_id": str(path), "status": "completed", "detections": []}
        try:
            image = load_image(path)
            detections = detect(image, {"BIC", "TYPESIZE"})
            for kind, box, score in detections:
                text = read_crop(image, box)
                record["detections"].append({"class": kind, "box": box, "score": score,
                                             "prediction": text})
        except Exception as error:
            record["status"] = "processing_error"
            record["error"] = str(error)
            errors.append({"sample_id": str(path), "status": record["status"], "error": str(error)})
        records.append(record)
    if not records:
        raise ValueError("입력 위치에 지원하는 이미지가 없습니다.")
    return {"status": "inference_only", "metrics_available": False,
            "metrics_note": "정답 라벨이 없는 입력이므로 정확도와 CER를 계산하지 않았습니다.",
            "processing": {"samples_seen": len(records),
                           "samples_processed": sum(r["status"] == "completed" for r in records),
                           "samples_failed": sum(r["status"] == "processing_error" for r in records)},
            "predictions": records, "errors": errors}


def evaluate(args):
    import tensorflow as tf

    devices = tf.config.list_physical_devices("GPU")
    if args.device == "gpu" and not devices:
        raise ValueError("TensorFlow가 GPU를 인식하지 못했습니다.")
    device = "/GPU:0" if args.device == "gpu" else "/CPU:0"
    if args.device == "auto":
        device = "/GPU:0" if devices else "/CPU:0"
    tf, width, height, recognize, model_kind, config_path, net, names = _resolve_models(args, device)

    def detect(image, allowed):
        return detect_boxes(net, image, names, allowed, args.score_threshold, args.nms_threshold)

    def read_crop(image, box):
        return recognize(prepare_crop(image, box, width, height))

    if args.annotations:
        labels = labeled_images(args.annotations, args.label_root or args.annotations, args.image_root,
                                strict=False)
        report = annotation_summary(
            labels, load_image,
            lambda image: [(kind, box) for kind, box, _ in detect(image, {"BIC", "TYPESIZE"})],
            read_crop, args.iou_threshold,
        )
    elif args.manifest:
        report = _manifest_evaluation(args, detect, read_crop)
    else:
        report = _image_inference(args, detect, read_crop)
    report["run_metadata"] = {"data_kind": args.data_kind, "input_mode": "annotations" if args.annotations else
                              "manifest" if args.manifest else "unlabeled_images",
                              "model_kind": model_kind, "device": device,
                              "tensorflow_gpu_visible": bool(devices)}
    return report


def _unique_output_dir(root):
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid.uuid4().hex[:6]
    path = root / run_id
    path.mkdir(exist_ok=False)
    return run_id, path


def _write_processing_summary(path, report):
    """JSON의 표본 분모·제외·실패 상태를 한 행당 지표로 CSV에 저장합니다."""
    rows = []
    for section in ("processing", "evaluation_scope"):
        rows.extend({"section": section, "metric": key, "value": value}
                    for key, value in report.get(section, {}).items())
    records = report.get("samples", report.get("predictions", []))
    status_counts = Counter(row.get("status", "unknown") for row in records)
    rows.extend({"section": "sample_status", "metric": key, "value": value}
                for key, value in sorted(status_counts.items()))
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("section", "metric", "value"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _write_run(args, report, started, elapsed):
    import cv2
    import numpy as np
    import tensorflow as tf

    run_id, output = _unique_output_dir(args.output)
    config = {"experiment_id": run_id, "data_kind": args.data_kind,
              "input_mode": "annotations" if args.annotations else "manifest" if args.manifest else "unlabeled_images",
              "input": {"manifest": str(args.manifest.resolve()) if args.manifest else None,
                        "annotations": str(args.annotations.resolve()) if args.annotations else None,
                        "image_root": str(args.image_root.resolve()) if args.image_root else None,
                        "images": str(args.images.resolve()) if args.images else None},
              "models": {"yolo_config": str(args.yolo_config.resolve()),
                         "yolo_weights": str(args.yolo_weights.resolve()),
                         "yolo_names": str(args.yolo_names.resolve()),
                         "crnn_weights": str(args.crnn_weights.resolve()) if args.crnn_weights else None,
                         "saved_model": str(args.saved_model.resolve()) if args.saved_model else None,
                         "recognizer_config": str(args.recognizer_config.resolve()) if args.recognizer_config else None},
              "thresholds": {"score": args.score_threshold, "nms": args.nms_threshold,
                             "iou": args.iou_threshold},
              "device_requested": args.device, "device_used": report.get("run_metadata", {}).get("device"),
              "environment": {"python": platform.python_version(), "tensorflow": tf.__version__,
                              "opencv": cv2.__version__, "numpy": np.__version__},
              "started_at_utc": started, "duration_seconds": elapsed}
    (output / "experiment_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    report["experiment_id"] = run_id
    (output / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                        allow_nan=False) + "\n", encoding="utf-8")
    detection = report.get("detection", {}).get("by_class", {})
    with (output / "detection_metrics.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = ("class", "status", "tp", "fp", "fn", "precision", "recall", "f1",
                  "mean_matched_iou", "duplicates", "truth_count")
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for kind, values in detection.items():
            writer.writerow({"class": kind, **values})
    recognition_rows = []
    scope_rows = [("recognition_matched", "matched_only"), ("recognition", "all_truth")]
    if report.get("run_metadata", {}).get("input_mode") == "manifest":
        scope_rows = [("recognition_available", "prediction_available"), ("recognition", "all_truth")]
    for scope_key, scope_name in scope_rows:
        for kind, values in report.get(scope_key, {}).items():
            recognition_rows.append({"scope": scope_name, "class": kind, **values})
    with (output / "recognition_metrics.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = ("scope", "class", "status", "samples", "exact_match_rate", "character_error_rate",
                  "reference_characters", "edit_distance", "insertions", "deletions", "substitutions",
                  "iso_syntax_rate")
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(recognition_rows)
    _write_processing_summary(output / "processing_summary.csv", report)
    counts = Counter(item.get("status", "unknown") for item in report.get("errors", []))
    with (output / "error_summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("status", "count"), lineterminator="\n")
        writer.writeheader()
        writer.writerows({"status": key, "count": value} for key, value in sorted(counts.items()))
    return output


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("yolo-config", "yolo-weights", "yolo-names"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path)
    inputs.add_argument("--annotations", type=Path)
    inputs.add_argument("--images", type=Path, help="정답 없이 추론할 이미지 또는 이미지 디렉터리")
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--label-root", type=Path)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--saved-model", type=Path)
    models.add_argument("--crnn-weights", "--legacy-weights", dest="crnn_weights", type=Path)
    parser.add_argument("--recognizer-config", "--crnn-config", dest="recognizer_config", type=Path)
    parser.add_argument("--data-kind", choices=("approved_local_data", "synthetic_text_images"), required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--score-threshold", type=float, default=0.5)
    parser.add_argument("--nms-threshold", type=float, default=0.4)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--device", choices=("cpu", "gpu", "auto"), default="cpu")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.annotations and not args.image_root:
        parser.error("--annotations에는 --image-root가 필요합니다.")
    if args.label_root and not args.annotations:
        parser.error("--label-root는 --annotations와 함께 사용합니다.")
    if args.image_root and not args.annotations:
        parser.error("--image-root는 --annotations와 함께 사용합니다.")
    if args.recognizer_config and not args.saved_model:
        parser.error("--recognizer-config는 --saved-model과 함께 사용합니다.")
    if args.data_kind == "synthetic_text_images" and args.annotations:
        parser.error("synthetic_text_images는 단일 문자열 Manifest 또는 무라벨 이미지 입력을 사용합니다.")
    if args.saved_model and not args.recognizer_config:
        parser.error("--saved-model에는 --recognizer-config가 필요합니다.")
    if not all(0 < value < 1 for value in (args.score_threshold, args.nms_threshold)):
        parser.error("YOLO score 및 NMS 임계값은 0과 1 사이여야 합니다.")
    if not 0 < args.iou_threshold <= 1:
        parser.error("IoU 임계값은 0보다 크고 1 이하여야 합니다.")
    try:
        started = datetime.now(timezone.utc).isoformat()
        begin = time.perf_counter()
        report = evaluate(args)
        elapsed = time.perf_counter() - begin
        output = _write_run(args, report, started, elapsed)
        print(json.dumps({"status": report["status"], "experiment_id": report["experiment_id"],
                          "output_dir": str(output.resolve()), "processing": report.get("processing", {})},
                         ensure_ascii=False, indent=2))
    except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
