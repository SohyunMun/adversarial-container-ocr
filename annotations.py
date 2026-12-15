"""AI Hub JSON 라벨을 검증하고 IoU 기반 검출·OCR 평가를 수행합니다."""

import json
import math
from collections import Counter, defaultdict

from evaluation import ocr_summary

SUPPORTED_CLASSES = ("BIC", "TYPESIZE")
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


class AnnotationRows(list):
    """평가 대상 행과 지원하지 않는 라벨 경고를 함께 유지합니다."""

    def __init__(self, rows=(), warnings=()):
        super().__init__(rows)
        self.warnings = list(warnings)


class LabeledImageRows(list):
    """Valid input pairs and preflight exclusions for annotated evaluation."""

    def __init__(self, rows=(), issues=(), unavailable=()):
        super().__init__(rows)
        self.issues = list(issues)
        self.unavailable = list(unavailable)


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(a, b, c, d):
    ab_c, ab_d = _cross(a, b, c), _cross(a, b, d)
    cd_a, cd_b = _cross(c, d, a), _cross(c, d, b)

    def on_segment(first, point, last):
        return (min(first[0], last[0]) <= point[0] <= max(first[0], last[0]) and
                min(first[1], last[1]) <= point[1] <= max(first[1], last[1]))

    if ab_c == 0 and on_segment(a, c, b):
        return True
    if ab_d == 0 and on_segment(a, d, b):
        return True
    if cd_a == 0 and on_segment(c, a, d):
        return True
    if cd_b == 0 and on_segment(c, b, d):
        return True
    return (ab_c > 0) != (ab_d > 0) and (cd_a > 0) != (cd_b > 0)


def polygon_errors(points, image_size=None):
    """네 꼭짓점 Polygon의 좌표, 면적, 교차 및 영상 범위를 확인합니다."""
    errors = []
    if not isinstance(points, (list, tuple)) or len(points) != 4:
        return ["polygon_must_have_four_points"]
    normalized = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return ["polygon_point_must_be_xy_pair"]
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in point):
            return ["polygon_coordinates_must_be_finite_numbers"]
        normalized.append((float(point[0]), float(point[1])))
    if len(set(normalized)) != 4:
        errors.append("polygon_has_duplicate_vertices")
    if abs(sum(normalized[i][0] * normalized[(i + 1) % 4][1] -
               normalized[(i + 1) % 4][0] * normalized[i][1] for i in range(4))) <= 1e-9:
        errors.append("polygon_area_is_zero")
    if _segments_intersect(normalized[0], normalized[1], normalized[2], normalized[3]) or \
       _segments_intersect(normalized[1], normalized[2], normalized[3], normalized[0]):
        errors.append("polygon_self_intersects_or_has_invalid_order")
    turns = [_cross(normalized[index], normalized[(index + 1) % 4], normalized[(index + 2) % 4])
             for index in range(4)]
    if not (all(turn > 0 for turn in turns) or all(turn < 0 for turn in turns)):
        errors.append("polygon_vertices_must_follow_convex_boundary_order")
    if image_size is not None:
        width, height = image_size
        if any(x < 0 or y < 0 or x > width or y > height for x, y in normalized):
            errors.append("polygon_outside_image_bounds")
    return errors


def validate_annotation_document(document, image_size=None):
    """라벨 JSON 구조를 확인하고 유효한 BIC/TYPESIZE Annotation만 반환합니다."""
    errors, warnings, truth = [], [], []
    class_counts = Counter()
    if not isinstance(document, dict):
        return {"valid": False, "errors": [{"code": "root_must_be_object"}],
                "warnings": [], "annotations": [], "class_counts": {}, "empty_annotations": False}
    annotations = document.get("annotations")
    if not isinstance(annotations, list):
        return {"valid": False, "errors": [{"code": "annotations_must_be_array"}],
                "warnings": [], "annotations": [], "class_counts": {}, "empty_annotations": False}
    seen = set()
    for index, item in enumerate(annotations):
        prefix = {"annotation_index": index}
        if not isinstance(item, dict) or not isinstance(item.get("bbox"), dict):
            errors.append({**prefix, "code": "annotation_bbox_missing_or_invalid"})
            continue
        box = item["bbox"]
        kind = box.get("classid")
        if not isinstance(kind, str) or not kind.strip():
            errors.append({**prefix, "code": "classid_missing_or_invalid"})
            continue
        if kind not in SUPPORTED_CLASSES:
            warnings.append({**prefix, "code": "unsupported_class", "class": kind})
            continue
        points, text = box.get("points"), box.get("text")
        problems = polygon_errors(points, image_size)
        if problems:
            errors.extend({**prefix, "class": kind, "code": problem} for problem in problems)
            continue
        if not isinstance(text, str) or not text.strip():
            errors.append({**prefix, "class": kind, "code": "transcription_missing_or_empty"})
            continue
        key = (kind, tuple(tuple(float(value) for value in point) for point in points), text.strip())
        if key in seen:
            errors.append({**prefix, "class": kind, "code": "duplicate_annotation"})
            continue
        seen.add(key)
        class_counts[kind] += 1
        truth.append((kind, points, text.strip()))
    return {"valid": not errors, "errors": errors, "warnings": warnings,
            "annotations": truth, "class_counts": dict(class_counts),
            "empty_annotations": not annotations}


def read_annotations(path):
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    report = validate_annotation_document(document)
    if report["errors"]:
        first = report["errors"][0]
        raise ValueError(f"Invalid annotation at index {first.get('annotation_index', '-')}: {first['code']}.")
    return AnnotationRows(report["annotations"], report["warnings"])


def labeled_images(annotations, label_root, image_root, strict=True):
    """상대 디렉터리·파일 stem 기준으로 JSON과 이미지를 일대일 연결합니다."""
    pairs, issues = pair_labeled_files(annotations, label_root, image_root)
    if issues and strict:
        raise ValueError(issues[0]["message"])
    if not pairs and not issues:
        raise ValueError("No JSON annotations found.")
    rows, unavailable = [], []
    for label, image in pairs:
        try:
            truth = read_annotations(label)
        except (UnicodeError, OSError) as error:
            if strict:
                raise
            unavailable.append({"sample": str(image), "status": "evaluation_unavailable",
                                "error": str(error), "label": str(label)})
        except ValueError as error:
            if strict:
                raise
            unavailable.append({"sample": str(image), "status": "invalid_annotation",
                                "error": str(error), "label": str(label)})
        else:
            rows.append((image, truth))
    return LabeledImageRows(rows, issues=issues, unavailable=unavailable)


def pair_labeled_files(annotations, label_root, image_root):
    """JSON 및 영상 파일을 매칭하고 누락·중복 경로를 반환합니다."""
    label_root, image_root = label_root.resolve(), image_root.resolve()
    labels = sorted((p for p in annotations.rglob("*") if p.is_file() and p.suffix.lower() == ".json"),
                    key=lambda p: p.as_posix().casefold())
    images = sorted((p for p in image_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                    key=lambda p: p.as_posix().casefold())
    image_index = defaultdict(list)
    for image in images:
        image_index[image.relative_to(image_root).with_suffix("").as_posix().casefold()].append(image)
    pairs, issues, seen = [], [], set()
    paired = set()
    for label in labels:
        try:
            relative = label.relative_to(label_root)
        except ValueError:
            issues.append({"code": "label_outside_root", "path": str(label),
                           "message": "Annotation file is outside the supplied label root."})
            continue
        stem = relative.with_suffix("")
        if stem.suffix.lower() in IMAGE_EXTENSIONS:
            stem = stem.with_suffix("")
        key = stem.as_posix().casefold()
        if key in seen:
            issues.append({"code": "duplicate_sample_path", "path": relative.as_posix(),
                           "message": "Multiple annotations resolve to the same sample path."})
            continue
        seen.add(key)
        candidates = image_index.get(key, [])
        if not candidates:
            issues.append({"code": "image_missing", "path": relative.as_posix(),
                           "message": "No supported image matches this annotation."})
        elif len(candidates) > 1:
            issues.append({"code": "image_match_ambiguous", "path": relative.as_posix(),
                           "message": "Annotation resolves to multiple image files."})
        else:
            pairs.append((label, candidates[0]))
            paired.add(candidates[0])
    for image in images:
        if image not in paired:
            issues.append({"code": "label_missing", "path": str(image),
                           "message": "No JSON annotation matches this image."})
    return pairs, issues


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
    if not math.isfinite(minimum_iou) or not 0 < minimum_iou <= 1:
        raise ValueError("IoU threshold must be finite and in (0, 1].")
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
    """IoU가 높은 쌍부터 선택하고 동점은 정답·검출 인덱스 순으로 정합니다."""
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
        "status": "ok" if tp + fp + fn else "no_targets",
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def annotation_summary(images, load_image, detect, read_crop, minimum_iou):
    if not math.isfinite(minimum_iou) or not 0 < minimum_iou <= 1:
        raise ValueError("IoU threshold must be finite and in (0, 1].")
    image_rows = list(images)
    preflight_issues = getattr(images, "issues", ())
    preflight_unavailable = getattr(images, "unavailable", ())
    excluded = {}
    for row in preflight_unavailable:
        key = str(row.get("sample", "unknown"))
        excluded.setdefault(key, {"sample": key, "status": "invalid_annotation", "reasons": []})
        excluded[key]["reasons"].append(row)
    for issue in preflight_issues:
        key = str(issue.get("path", "unknown"))
        excluded.setdefault(key, {"sample": key, "status": "evaluation_unavailable", "reasons": []})
        excluded[key]["reasons"].append(issue)
    image_count = len(image_rows) + len(excluded)
    processed = 0
    truth_counts, found_counts, duplicates = Counter(), Counter(), Counter()
    overlaps, pairs, matched_pairs = defaultdict(list), defaultdict(list), defaultdict(list)
    failures, warnings = [], []
    sample_results = [{"sample": row["sample"], "status": row["status"], "truth_count": None,
                       "detections": None, "matches": None, "reasons": row["reasons"]}
                      for row in excluded.values()]
    for row in preflight_unavailable:
        failures.append({"sample": row.get("sample"), "status": row["status"],
                         "error": row.get("error"), "label": row.get("label")})
    for issue in preflight_issues:
        failures.append({"sample": issue.get("path"), "status": "evaluation_unavailable",
                         "code": issue.get("code"), "error": issue.get("message")})
    for path, truth in image_rows:
        warnings.extend({**warning, "sample": str(path)} for warning in getattr(truth, "warnings", ()))
        try:
            image = load_image(path)
        except Exception as error:
            failures.append({"sample": str(path), "status": "image_error", "error": str(error)})
            sample_results.append({"sample": str(path), "status": "image_error",
                                   "truth_count": len(truth), "detections": None, "matches": None})
            continue
        image_size = ((image.shape[1], image.shape[0])
                      if hasattr(image, "shape") and len(image.shape) >= 2 else None)
        invalid = [(index, polygon_errors(points, image_size))
                   for index, (_, points, _) in enumerate(truth)]
        invalid = [(index, errors) for index, errors in invalid if errors]
        if invalid:
            failures.append({"sample": str(path), "status": "invalid_annotation",
                             "annotations": [{"annotation_index": index, "errors": errors}
                                             for index, errors in invalid]})
            sample_results.append({"sample": str(path), "status": "invalid_annotation",
                                   "truth_count": len(truth), "detections": None, "matches": None})
            continue
        truth_counts.update(kind for kind, _, _ in truth)
        processed += 1
        detector_failed = False
        try:
            detections = detect(image)
        except Exception as error:
            failures.append({"sample": str(path), "status": "detection_error", "error": str(error)})
            detections = []
            detector_failed = True
        scores = qualifying_overlaps(truth, detections, minimum_iou)
        matches = assign_matches(scores)
        used = {di for di, _ in matches.values()}
        duplicate_indices = {di for _, ti, di in scores if ti in matches and di not in used}
        duplicates.update(detections[di][0] for di in duplicate_indices)
        found_counts.update(kind for kind, _ in detections)
        sample_status = "detection_error" if detector_failed else "completed"
        if not detector_failed and truth and not matches:
            sample_status = "detection_failed"
        elif not detector_failed and len(matches) < len(truth):
            sample_status = "partial_detection"
        for i, (kind, _, text) in enumerate(truth):
            prediction = ""
            if i in matches:
                di, overlap = matches[i]
                overlaps[kind].append(overlap)
                try:
                    prediction = read_crop(image, detections[di][1])
                    if not isinstance(prediction, str):
                        raise TypeError("Recognizer output must be a string.")
                except Exception as error:
                    failures.append({"sample": str(path), "annotation_index": i,
                                     "status": "recognition_error", "error": str(error)})
                    prediction = ""
                    sample_status = "recognition_error"
                matched_pairs[kind].append((text, prediction))
            pairs[kind].append((text, prediction))
        sample_results.append({"sample": str(path), "status": sample_status,
                               "truth_count": len(truth), "detections": len(detections),
                               "matches": len(matches)})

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

    error_count = len(failures)
    status_counts = Counter(row["status"] for row in sample_results)
    recognition_error_samples = {str(row.get("sample")) for row in failures
                                 if row.get("status") == "recognition_error"}
    system_failure_sample_count = sum(
        row["status"] in ("image_error", "detection_error", "recognition_error")
        for row in sample_results
    )
    model_denominator_samples = processed
    invalid_annotation_samples = status_counts["invalid_annotation"]
    image_processing_failures = status_counts["image_error"]
    unavailable_samples = status_counts["evaluation_unavailable"]
    return {
        "status": "no_samples" if not image_count else "partial" if error_count else "completed",
        "images": image_count,
        "processing": {"images_seen": image_count, "images_processed": processed,
                       "images_in_model_metrics": model_denominator_samples,
                       "images_unscored": image_count - model_denominator_samples,
                       "image_processing_failure_samples": image_processing_failures,
                       "images_failed": image_processing_failures,
                       "evaluation_unavailable_samples": unavailable_samples,
                       "invalid_annotation_samples": invalid_annotation_samples,
                       "detection_error_samples": sum(r["status"] == "detection_error" for r in sample_results),
                       "detection_failed_samples": sum(r["status"] == "detection_failed" for r in sample_results),
                       "partial_detection_samples": sum(r["status"] == "partial_detection" for r in sample_results),
                       "recognition_failure_samples": len(recognition_error_samples),
                       "recognition_failures": sum(e["status"] == "recognition_error" for e in failures),
                       "normal_model_run_samples": sum(
                           row["status"] in ("completed", "detection_failed", "partial_detection")
                           for row in sample_results
                       ),
                       "system_failure_samples": system_failure_sample_count},
        "evaluation_scope": {"model_metric_image_denominator": model_denominator_samples,
                             "model_metric_annotation_denominator": sum(truth_counts.values()),
                             "image_processing_failures_excluded": image_processing_failures,
                             "invalid_annotations_excluded": invalid_annotation_samples,
                             "evaluation_unavailable_excluded": unavailable_samples,
                             "detector_errors_counted_as_misses": True,
                             "recognition_errors_counted_as_empty_predictions": True},
        "samples": sample_results, "errors": failures, "warnings": warnings,
        "iou_threshold": minimum_iou,
        "detection": {**stats(len(all_ious), sum(found_counts.values()), sum(truth_counts.values()),
                              all_ious, sum(duplicates.values())), "by_class": by_class},
        "recognition": recognize(pairs), "recognition_matched": recognize(matched_pairs),
    }
