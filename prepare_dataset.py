"""로컬 이미지·AI Hub JSON·Manifest를 검증하고 집계 결과를 저장합니다."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from annotations import IMAGE_EXTENSIONS, SUPPORTED_CLASSES, pair_labeled_files, validate_annotation_document


DATA_KINDS = ("approved_local_data", "synthetic_text_images", "synthetic_boxes_and_strings")


def _relative(path, root):
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


def _polygon_area(points):
    return abs(sum(points[i][0] * points[(i + 1) % len(points)][1] -
                   points[(i + 1) % len(points)][0] * points[i][1]
                   for i in range(len(points))) / 2)


def _load_image_size(path):
    import cv2
    import numpy as np

    raw = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR) if raw.size else None
    if image is None:
        raise ValueError("이미지를 디코딩할 수 없습니다.")
    height, width = image.shape[:2]
    if width < 1 or height < 1:
        raise ValueError("이미지 너비와 높이는 1 이상이어야 합니다.")
    return width, height


def _manifest_rows(path):
    issues, rows = [], []
    seen, splits = set(), defaultdict(set)
    try:
        stream = path.open(encoding="utf-8-sig", newline="")
    except OSError as error:
        return rows, [{"code": "manifest_unreadable", "path": str(path), "message": str(error)}]
    with stream:
        reader = csv.DictReader(stream)
        if not {"image", "reference"} <= set(reader.fieldnames or []):
            return rows, [{"code": "manifest_columns_missing", "path": str(path),
                           "message": "Manifest에는 image,reference 열이 필요합니다."}]
        for line, row in enumerate(reader, 2):
            image, reference = row.get("image"), row.get("reference")
            if not image or not image.strip() or reference is None or not reference.strip():
                issues.append({"code": "manifest_field_missing", "row": line,
                               "message": "image와 reference는 비어 있지 않아야 합니다."})
                continue
            image_path = (path.parent / image).resolve()
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                issues.append({"code": "unsupported_image_extension", "row": line,
                               "path": image, "message": "지원하지 않는 이미지 확장자입니다."})
            if not image_path.is_file():
                issues.append({"code": "manifest_image_missing", "row": line,
                               "path": image, "message": "Manifest가 가리키는 이미지를 찾을 수 없습니다."})
            key = image_path.as_posix().casefold()
            if key in seen:
                issues.append({"code": "duplicate_manifest_sample", "row": line,
                               "path": image, "message": "Manifest에 같은 이미지가 두 번 나타납니다."})
            seen.add(key)
            split = (row.get("split") or "").strip().casefold()
            if split:
                splits[split].add(key)
            rows.append({"row": line, "image": image, "image_path": image_path,
                         "reference": reference.strip(), "split": split})
    split_names = sorted(splits)
    for index, first in enumerate(split_names):
        for second in split_names[index + 1:]:
            for duplicate in sorted(splits[first] & splits[second]):
                issues.append({"code": "split_overlap", "path": duplicate,
                               "splits": [first, second],
                               "message": "같은 이미지가 서로 다른 데이터 분할에 포함되어 있습니다."})
    return rows, issues


def validate_dataset(image_root=None, label_root=None, manifest=None,
                     data_kind="approved_local_data"):
    """이미지·라벨 연결, 구조, 좌표, 중복 및 분포를 계산합니다."""
    if data_kind not in DATA_KINDS:
        raise ValueError(f"data_kind는 {', '.join(DATA_KINDS)} 중 하나여야 합니다.")
    image_root = Path(image_root).resolve() if image_root else None
    label_root = Path(label_root).resolve() if label_root else None
    manifest = Path(manifest).resolve() if manifest else None
    if image_root is None and manifest is None:
        raise ValueError("--image-root 또는 --manifest 중 하나가 필요합니다.")
    if label_root is not None and image_root is None:
        raise ValueError("--label-root를 사용할 때 --image-root도 지정해야 합니다.")
    if image_root is not None and not image_root.is_dir():
        raise ValueError(f"이미지 디렉터리를 찾을 수 없습니다: {image_root}")
    if label_root is not None and not label_root.is_dir():
        raise ValueError(f"라벨 디렉터리를 찾을 수 없습니다: {label_root}")
    if manifest is not None and not manifest.is_file():
        raise ValueError(f"Manifest 파일을 찾을 수 없습니다: {manifest}")
    if manifest is not None and (image_root is not None or label_root is not None):
        raise ValueError("Manifest와 이미지·JSON 라벨 경로는 한 번에 하나의 입력 방식으로 지정하세요.")

    issues, warnings, image_records, dimension_counts = [], [], [], Counter()
    class_stats = defaultdict(lambda: {"regions": 0, "text_lengths": [], "box_widths": [],
                                       "box_heights": [], "aspect_ratios": [], "areas": []})
    image_paths = []
    if image_root is not None:
        all_files = sorted((p for p in image_root.rglob("*") if p.is_file()),
                           key=lambda p: p.as_posix().casefold())
        image_paths = [p for p in all_files if p.suffix.lower() in IMAGE_EXTENSIONS]
        for path in all_files:
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                issues.append({"code": "unsupported_image_extension", "path": _relative(path, image_root),
                               "message": "지원하지 않는 파일 확장자입니다."})
        basenames = Counter(p.name.casefold() for p in image_paths)
        for path in image_paths:
            sample_id = _relative(path, image_root)
            record = {"sample_id": sample_id, "status": "valid", "width": None, "height": None}
            try:
                width, height = _load_image_size(path)
                record.update(width=width, height=height)
                dimension_counts[(width, height)] += 1
            except Exception as error:
                record["status"] = "image_error"
                issues.append({"code": "image_decode_failed", "path": sample_id,
                               "message": str(error)})
            if basenames[path.name.casefold()] > 1:
                record["duplicate_basename"] = True
                warnings.append({"code": "duplicate_image_basename", "path": sample_id,
                                 "severity": "warning"})
            image_records.append(record)

    label_records, pair_count = [], 0
    if label_root is not None and image_root is not None:
        pairs, pairing_issues = pair_labeled_files(label_root, label_root, image_root)
        issues.extend({**issue, "path": (_relative(Path(issue["path"]), label_root)
                                         if Path(issue["path"]).is_absolute() else issue["path"])}
                      for issue in pairing_issues)
        pair_count = len(pairs)
        for label, image in pairs:
            label_id = _relative(label, label_root)
            sample_record = {"sample_id": _relative(image, image_root), "label_id": label_id,
                             "status": "valid", "annotation_count": 0, "unsupported_classes": 0}
            try:
                document = json.loads(label.read_text(encoding="utf-8-sig"))
                image_record = next((r for r in image_records if r["sample_id"] == sample_record["sample_id"]), None)
                image_size = (image_record["width"], image_record["height"]) if image_record and image_record["width"] else None
                report = validate_annotation_document(document, image_size)
                sample_record["annotation_count"] = len(report["annotations"])
                sample_record["unsupported_classes"] = len(report["warnings"])
                warnings.extend({**warning, "path": label_id, "severity": "warning"}
                                for warning in report["warnings"])
                if report["errors"]:
                    sample_record["status"] = "invalid_annotation"
                    for error in report["errors"]:
                        issues.append({**error, "code": error["code"], "path": label_id})
                for kind, points, text in ([] if report["errors"] else report["annotations"]):
                    values = class_stats[kind]
                    values["regions"] += 1
                    values["text_lengths"].append(len(text.strip()))
                    xs, ys = [point[0] for point in points], [point[1] for point in points]
                    width, height = max(xs) - min(xs), max(ys) - min(ys)
                    values["box_widths"].append(width)
                    values["box_heights"].append(height)
                    values["aspect_ratios"].append(width / height if height else None)
                    values["areas"].append(_polygon_area(points))
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError) as error:
                sample_record["status"] = "invalid_json"
                issues.append({"code": "annotation_json_invalid", "path": label_id,
                               "message": str(error)})
            label_records.append(sample_record)

    manifest_records = []
    if manifest is not None:
        manifest_rows, manifest_issues = _manifest_rows(manifest)
        issues.extend(manifest_issues)
        for row in manifest_rows:
            record = {"sample_id": row["image"], "status": "valid", "reference_length": len(row["reference"]),
                      "split": row["split"]}
            if row["image_path"].is_file():
                try:
                    record["width"], record["height"] = _load_image_size(row["image_path"])
                except Exception as error:
                    record["status"] = "image_error"
                    issues.append({"code": "manifest_image_decode_failed", "row": row["row"],
                                   "path": row["image"], "message": str(error)})
            else:
                record["status"] = "image_missing"
            manifest_records.append(record)

    all_records = image_records if image_root is not None else manifest_records
    class_summary = {}
    for kind in SUPPORTED_CLASSES:
        values = class_stats[kind]
        lengths = values["text_lengths"]
        class_summary[kind] = {
            "regions": values["regions"],
            "mean_text_length": sum(lengths) / len(lengths) if lengths else None,
            "min_text_length": min(lengths) if lengths else None,
            "max_text_length": max(lengths) if lengths else None,
            "mean_box_width": sum(values["box_widths"]) / len(values["box_widths"]) if values["box_widths"] else None,
            "mean_box_height": sum(values["box_heights"]) / len(values["box_heights"]) if values["box_heights"] else None,
            "mean_aspect_ratio": (sum(v for v in values["aspect_ratios"] if v is not None) /
                                   sum(v is not None for v in values["aspect_ratios"]))
                                  if any(v is not None for v in values["aspect_ratios"]) else None,
            "mean_polygon_area": sum(values["areas"]) / len(values["areas"]) if values["areas"] else None,
            "text_length_counts": dict(sorted(Counter(lengths).items())),
        }
    image_sizes = [{"width": width, "height": height, "images": count}
                   for (width, height), count in sorted(dimension_counts.items())]
    invalid_images = sum(record["status"] != "valid" for record in all_records)
    status = "valid" if not issues else "invalid"
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_kind": data_kind,
        "status": status if all_records else "invalid" if issues else "no_samples",
        "input": {"image_root": str(image_root) if image_root else None,
                  "label_root": str(label_root) if label_root else None,
                  "manifest": str(manifest) if manifest else None},
        "summary": {
            "images_total": len(image_records) if image_root is not None else len(manifest_records),
            "images_valid": sum(record["status"] == "valid" for record in all_records),
            "images_invalid": invalid_images,
            "duplicate_image_basenames": sum(bool(r.get("duplicate_basename")) for r in image_records),
            "labels_total": (sum(1 for path in label_root.rglob("*")
                                 if path.is_file() and path.suffix.lower() == ".json") if label_root else 0),
            "paired_samples": pair_count,
            "annotations_valid": sum(v["regions"] for v in class_stats.values()),
            "unsupported_annotations": sum(record["unsupported_classes"] for record in label_records),
            "errors": len(issues), "warnings": len(warnings),
            "excluded_samples": invalid_images + sum(issue["code"] in ("image_missing", "label_missing") for issue in issues),
        },
        "image_dimensions": image_sizes,
        "class_summary": class_summary,
        "samples": all_records,
        "labels": label_records,
        "manifest": manifest_records,
        "errors": issues, "warnings": warnings,
    }


def _unique_run_dir(root):
    root.mkdir(parents=True, exist_ok=True)
    base = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    target = root / base
    index = 0
    while target.exists():
        index += 1
        target = root / f"{base}-{index:02d}"
    target.mkdir(exist_ok=False)
    return target


def write_report(report, output_root):
    output = _unique_run_dir(Path(output_root))
    report["output_dir"] = str(output.resolve())
    (output / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                                allow_nan=False) + "\n", encoding="utf-8")
    with (output / "image_summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("width", "height", "images"), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report["image_dimensions"])
    with (output / "class_summary.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = ("class", "regions", "mean_text_length", "min_text_length", "max_text_length",
                  "mean_box_width", "mean_box_height", "mean_aspect_ratio", "mean_polygon_area")
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        for kind, values in report["class_summary"].items():
            writer.writerow({"class": kind, **values})
    with (output / "sample_validation.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = ("sample_id", "label_id", "status", "width", "height", "annotation_count",
                  "unsupported_classes", "reference_length", "split")
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["samples"] or report["manifest"])
    with (output / "validation_errors.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = ("code", "path", "row", "annotation_index", "class", "message")
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["errors"])
    with (output / "validation_warnings.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("code", "path", "annotation_index", "class"),
                                lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["warnings"])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--label-root", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--data-kind", choices=DATA_KINDS, default="approved_local_data")
    parser.add_argument("--output", type=Path, default=Path("outputs/dataset_validation"))
    args = parser.parse_args()
    try:
        report = validate_dataset(args.image_root, args.label_root, args.manifest, args.data_kind)
        output = write_report(report, args.output)
        print(json.dumps({"status": report["status"], "summary": report["summary"],
                          "output_dir": str(output.resolve())}, ensure_ascii=False, indent=2))
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
