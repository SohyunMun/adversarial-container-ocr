import itertools
import tempfile
import unittest
from pathlib import Path

from analysis import synthetic, write_csv
from evaluation import edit_counts, ocr_summary


def reference_distance(a, b):
    row = list(range(len(b) + 1))
    for i, char in enumerate(a, 1):
        next_row = [i]
        for j, other in enumerate(b, 1):
            next_row.append(min(row[j] + 1, next_row[-1] + 1, row[j-1] + (char != other)))
        row = next_row
    return row[-1]


class AnalysisTests(unittest.TestCase):
    def test_error_counts_match_levenshtein_and_ties_are_deterministic(self):
        strings = ["".join(s) for size in range(4) for s in itertools.product("ab", repeat=size)]
        for a, b in itertools.product(strings, repeat=2):
            self.assertEqual(sum(edit_counts(a, b).values()), reference_distance(a, b))
        self.assertEqual(edit_counts("ab", "ba"), dict(insertions=0, deletions=0, substitutions=2))
        self.assertEqual(ocr_summary([("ABC", "AB")])["by_reference_length"][3]["deletions"], 1)

    def test_detection_and_recognition_keep_separate_denominators(self):
        report = synthetic(43)
        self.assertEqual(report, synthetic(43))
        for name, metrics in report["detection"]["by_class"].items():
            all_text = report["recognition"][name]
            found = report["recognition_matched"][name]
            self.assertEqual(metrics["truth_count"], all_text["samples"])
            self.assertEqual(metrics["tp"], found["samples"])
            self.assertEqual(metrics["truth_count"] - metrics["tp"], metrics["fn"])
            self.assertLessEqual(metrics["duplicates"], metrics["fp"])
            self.assertGreaterEqual(all_text["deletions"], found["deletions"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "study.csv"
            write_csv(report, path)
            self.assertEqual(len(path.read_text().splitlines()), 7)
