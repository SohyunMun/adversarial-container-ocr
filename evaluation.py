"""정답과 예측 문자열로 문자 인식 성능을 집계합니다."""

import argparse
import csv
import json
import re
from pathlib import Path

CODE_PATTERN = re.compile(r"[A-Z]{3}[UJZ][0-9]{7}")


def normalize(text):
    if not isinstance(text, str):
        raise ValueError("OCR text fields must be strings.")
    return "".join(text.upper().split())


def edit_counts(reference, prediction):
    """최소 비용이 같으면 대각선, 삭제, 삽입 순으로 선택합니다."""
    row = [(j, 0, 0) for j in range(len(prediction) + 1)]
    for i, a in enumerate(reference, 1):
        next_row = [(0, i, 0)]
        for j, b in enumerate(prediction, 1):
            ins, delete, sub = row[j - 1]
            diagonal = (ins, delete, sub + (a != b))
            ins, delete, sub = row[j]
            deletion = (ins, delete + 1, sub)
            ins, delete, sub = next_row[-1]
            insertion = (ins + 1, delete, sub)
            next_row.append(min((diagonal, deletion, insertion), key=sum))
        row = next_row
    return dict(zip(("insertions", "deletions", "substitutions"), row[-1]))


def edit_distance(reference, prediction):
    return sum(edit_counts(reference, prediction).values())


def ocr_summary(pairs):
    def summarize(rows):
        edits = {key: sum(row[3][key] for row in rows) for key in ("insertions", "deletions", "substitutions")}
        characters = sum(row[0] for row in rows)
        count = len(rows)
        return {"status": "ok" if count else "no_samples",
                "samples": count,
                "exact_match_rate": sum(row[1] for row in rows) / count if count else None,
                "character_error_rate": sum(edits.values()) / characters if characters else None,
                "iso_syntax_rate": sum(row[2] for row in rows) / count if count else None,
                "reference_characters": characters, "edit_distance": sum(edits.values()), **edits}

    from collections import defaultdict

    by_length = defaultdict(list)
    for reference, prediction in pairs:
        reference, prediction = normalize(reference), normalize(prediction)
        if not reference:
            raise ValueError("정답에는 비어 있지 않은 문자열이 필요합니다.")
        by_length[len(reference)].append((len(reference), reference == prediction,
                                         CODE_PATTERN.fullmatch(prediction) is not None,
                                         edit_counts(reference, prediction)))
    if not by_length:
        empty = summarize([])
        empty["by_reference_length"] = {}
        return empty
    report = summarize([row for group in by_length.values() for row in group])
    report["by_reference_length"] = {length: summarize(rows) for length, rows in sorted(by_length.items())}
    return report


def manifest_rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(fields) <= set(reader.fieldnames or []):
            raise ValueError(f"CSV needs {','.join(fields)} columns.")
        for row in reader:
            values = tuple(row[field] for field in fields)
            if any(value is None for value in values):
                raise ValueError("CSV has a row with missing fields.")
            yield values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(ocr_summary(manifest_rows(args.predictions, ("reference", "prediction"))), indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
