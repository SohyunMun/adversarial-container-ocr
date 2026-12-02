"""Report aggregate OCR accuracy from a local labeled manifest."""

import argparse
import csv
import json
import re
from pathlib import Path

CODE_PATTERN = re.compile(r"[A-Z]{3}[UJZ][0-9]{7}")


def normalize(text):
    return "".join(text.upper().split())


def edit_distance(reference, prediction):
    row = list(range(len(prediction) + 1))
    for i, a in enumerate(reference, 1):
        next_row = [i]
        for j, b in enumerate(prediction, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j - 1] + (a != b)))
        row = next_row
    return row[-1]


def ocr_summary(pairs):
    count = exact = formatted = edits = reference_characters = 0
    for reference, prediction in pairs:
        reference, prediction = normalize(reference), normalize(prediction)
        if not reference:
            raise ValueError("Every row needs a nonempty truth label.")
        count += 1
        exact += reference == prediction
        formatted += CODE_PATTERN.fullmatch(prediction) is not None
        edits += edit_distance(reference, prediction)
        reference_characters += len(reference)
    if not count:
        raise ValueError("No labeled observations.")
    return {
        "samples": count,
        "exact_match_rate": exact / count,
        "character_error_rate": edits / reference_characters,
        "iso_syntax_rate": formatted / count,
    }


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
