"""AI Hub annotation pairing and independent one-to-one localization metrics."""

import json
import math

from evaluation import ocr_summary


def read_annotations(path):
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    truth = []
    for item in document.get("annotations", []):
        box = item.get("bbox", {})
        kind = box.get("classid")
        if kind not in ("BIC", "TYPESIZE"):
            continue
        points, text = box.get("points", []), box.get("text")
        if len(points) != 4 or any(
            not isinstance(p, (list, tuple)) or len(p) != 2 or
            any(type(v) not in (int, float) or not math.isfinite(v) for v in p)
            for p in points
        ):
            raise ValueError("BIC and TYPESIZE annotations need four finite coordinate pairs.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("BIC and TYPESIZE annotations need nonempty transcription.")
        truth.append((kind, points, text))
    return truth


def labeled_images(annotations, label_root, image_root):
    label_root = label_root.resolve()
    files = sorted(annotations.rglob("*.json"))
    if not files:
        raise ValueError("No JSON annotations found.")
    for label in files:
        try:
            relative = label.resolve().relative_to(label_root)
        except ValueError as error:
            raise ValueError("Each annotation must be inside the supplied label root.") from error
        candidates = [image_root / relative.with_suffix(ext) for ext in (".jpg", ".JPG", ".jpeg", ".png")]
        image = next((p for p in candidates if p.is_file()), None)
        if image is None:
            raise ValueError("No source image matches an annotation's relative path.")
        yield image, read_annotations(label)


def polygon_iou(first, second):
    import cv2
    import numpy as np

    a = cv2.convexHull(np.asarray(first, dtype=np.float32))
    b = cv2.convexHull(np.asarray(second, dtype=np.float32))
    area_a, area_b = cv2.contourArea(a), cv2.contourArea(b)
    if not area_a or not area_b:
        return 0.0
    intersection, _ = cv2.intersectConvexConvex(a, b)
    union = area_a + area_b - intersection
    return max(0.0, min(1.0, intersection / union)) if union > 0 else 0.0


def match_boxes(truth, detections, minimum_iou):
    scores = []
    for ti, (truth_class, points, _) in enumerate(truth):
        for di, (found_class, (x, y, w, h)) in enumerate(detections):
            if truth_class == found_class:
                box = [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]
                overlap = polygon_iou(points, box)
                if overlap >= minimum_iou:
                    scores.append((overlap, ti, di))
    used_truth, used_detections, matches = set(), set(), {}
    for overlap, ti, di in sorted(scores, key=lambda value: (-value[0], value[1], value[2])):
        if ti not in used_truth and di not in used_detections:
            matches[ti] = (di, overlap)
            used_truth.add(ti)
            used_detections.add(di)
    return matches


def detection_summary(true_positives, false_positives, false_negatives):
    tp, fp, fn = true_positives, false_positives, false_negatives
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def annotation_summary(images, load_image, detect, read_crop, minimum_iou):
    tp = fp = fn = count = 0
    overlap_sum = 0.0
    pairs = {"BIC": [], "TYPESIZE": []}
    for path, truth in images:
        image = load_image(path)
        detections = detect(image)
        matches = match_boxes(truth, detections, minimum_iou)
        tp += len(matches)
        fp += len(detections) - len(matches)
        fn += len(truth) - len(matches)
        count += 1
        for i, (kind, _, text) in enumerate(truth):
            prediction = ""
            if i in matches:
                di, overlap = matches[i]
                overlap_sum += overlap
                prediction = read_crop(image, detections[di][1])
            pairs[kind].append((text, prediction))
    if not any(pairs.values()):
        raise ValueError("No BIC or TYPESIZE labels found.")
    recognition = {}
    for kind, rows in pairs.items():
        if rows:
            report = ocr_summary(rows)
            if kind != "BIC":
                del report["iso_syntax_rate"]
            recognition[kind] = report
    return {
        "images": count, "iou_threshold": minimum_iou,
        "detection": {**detection_summary(tp, fp, fn), "mean_matched_iou": overlap_sum / tp if tp else None},
        "recognition": recognition,
    }
