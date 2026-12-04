"""AI Hub 라벨을 이미지와 연결하고 일대일 IoU 매칭으로 검출을 평가합니다."""

import json
import math
from collections import Counter, defaultdict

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


def qualifying_overlaps(truth, detections, minimum_iou):
    scores = []
    for ti, (truth_class, points, _) in enumerate(truth):
        for di, (found_class, (x, y, w, h)) in enumerate(detections):
            if truth_class == found_class:
                box = [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]
                overlap = polygon_iou(points, box)
                if overlap >= minimum_iou:
                    scores.append((overlap, ti, di))
    return scores


def assign_matches(scores):
    used_truth, used_detections, matches = set(), set(), {}
    for overlap, ti, di in sorted(scores, key=lambda value: (-value[0], value[1], value[2])):
        if ti not in used_truth and di not in used_detections:
            matches[ti] = (di, overlap)
            used_truth.add(ti)
            used_detections.add(di)
    return matches


def match_boxes(truth, detections, minimum_iou):
    return assign_matches(qualifying_overlaps(truth, detections, minimum_iou))


def detection_summary(true_positives, false_positives, false_negatives):
    tp, fp, fn = true_positives, false_positives, false_negatives
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def annotation_summary(images, load_image, detect, read_crop, minimum_iou):
    count = 0
    truth_counts, found_counts, duplicates = Counter(), Counter(), Counter()
    overlaps, pairs, matched_pairs = defaultdict(list), defaultdict(list), defaultdict(list)
    for path, truth in images:
        image = load_image(path)
        detections = detect(image)
        scores = qualifying_overlaps(truth, detections, minimum_iou)
        matches = assign_matches(scores)
        used = {di for di, _ in matches.values()}
        duplicate_indices = {di for _, ti, di in scores if ti in matches and di not in used}
        duplicates.update(detections[di][0] for di in duplicate_indices)
        truth_counts.update(kind for kind, _, _ in truth)
        found_counts.update(kind for kind, _ in detections)
        count += 1
        for i, (kind, _, text) in enumerate(truth):
            prediction = ""
            if i in matches:
                di, overlap = matches[i]
                overlaps[kind].append(overlap)
                prediction = read_crop(image, detections[di][1])
                matched_pairs[kind].append((text, prediction))
            pairs[kind].append((text, prediction))
    if not pairs:
        raise ValueError("BIC 또는 TYPESIZE 라벨이 필요합니다.")

    def stats(tp, found, truth_count, ious, duplicate_count):
        return {**detection_summary(tp, found - tp, truth_count - tp),
                "truth_count": truth_count, "duplicates": duplicate_count,
                "mean_matched_iou": sum(ious) / tp if tp else None}

    classes = sorted(truth_counts.keys() | found_counts.keys())
    by_class = {kind: stats(len(overlaps[kind]), found_counts[kind], truth_counts[kind],
                            overlaps[kind], duplicates[kind]) for kind in classes}
    all_ious = [iou for values in overlaps.values() for iou in values]

    def recognize(rows):
        report = {}
        for kind, values in rows.items():
            summary = ocr_summary(values)
            if kind != "BIC":
                summary.pop("iso_syntax_rate")
                for length in summary["by_reference_length"].values():
                    length.pop("iso_syntax_rate")
            report[kind] = summary
        return report

    return {
        "images": count, "iou_threshold": minimum_iou,
        "detection": {**stats(len(all_ious), sum(found_counts.values()), sum(truth_counts.values()),
                              all_ious, sum(duplicates.values())), "by_class": by_class},
        "recognition": recognize(pairs), "recognition_matched": recognize(matched_pairs),
    }
