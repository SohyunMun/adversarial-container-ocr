"""가상 상자와 문자열로 OCR 단계별 평가를 실행합니다."""

import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from annotations import annotation_summary


def rectangle(x, y, w, h):
    return [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]


def synthetic(seed, count=40):
    rng = random.Random(seed)
    labels, detections, words = [], {}, {}
    for image in range(count):
        truth = []
        found = []
        for kind, x, limit in (("BIC", 10, 8), ("TYPESIZE", 100, 5)):
            text = "".join(rng.choices("abcdef", k=rng.randint(3, limit)))
            truth.append((kind, rectangle(x, 10, 30, 14), text))
            if rng.random() < .24:
                continue
            box = (x + rng.randint(-3, 3), 10, 30, 14)
            found.append((kind, box))
            mode = rng.randrange(5)
            prediction = (text + "z", text[:-1], "z" + text[1:], text, text)[mode]
            words[image, box] = prediction
            if rng.random() < .22:
                found.append((kind, (x, 13, 30, 14)))
        labels.append((image, truth))
        detections[image] = found
    return annotation_summary(labels, lambda image: image, detections.__getitem__,
                              lambda image, box: words.get((image, box), ""), .5)


def write_csv(report, path):
    fields = ("scope", "class", "samples", "precision", "recall", "f1", "mean_matched_iou",
              "tp", "fp", "fn", "duplicates", "exact_match_rate", "character_error_rate",
              "reference_characters", "edit_distance", "insertions", "deletions", "substitutions")
    rows = []
    for scope, summary in (("detection", report["detection"]["by_class"]),
                           ("end_to_end", report["recognition"]), ("matched_only", report["recognition_matched"])):
        for kind, metrics in summary.items():
            row = {k: metrics[k] for k in fields if k in metrics}
            if scope == "detection":
                row["samples"] = metrics["truth_count"]
            rows.append({"scope": scope, "class": kind, **row})
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_report(report, path):
    from visualization import plot_ocr_report

    return plot_ocr_report(report, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--output", type=Path, default=Path("outputs/ocr_analysis"))
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    report = synthetic(args.seed)
    import cv2

    report.update(data_kind="synthetic_boxes_and_strings", seed=args.seed,
                  opencv_version=cv2.__version__, executed_at=datetime.now(timezone.utc).isoformat())
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "ocr_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                encoding="utf-8")
    write_csv(report, args.output / "recognition_metrics.csv")
    if args.figure:
        plot_report(report, args.figure)


if __name__ == "__main__":
    main()
