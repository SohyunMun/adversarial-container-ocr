import tempfile
import unittest
from pathlib import Path

from evaluation import manifest_rows, ocr_summary
from recognize import ctc_decode


class OcrTest(unittest.TestCase):
    def test_truth_agreement_and_syntax_are_independent(self):
        report = ocr_summary([("AAAU 0000000", "aaau0000000"), ("ABC", "ABD"), ("ABC", "")])
        self.assertEqual(report["samples"], 3)
        self.assertAlmostEqual(report["exact_match_rate"], 1 / 3)
        self.assertAlmostEqual(report["iso_syntax_rate"], 1 / 3)
        self.assertAlmostEqual(report["character_error_rate"], 4 / 17)

    def test_valid_syntax_does_not_imply_correct_recognition(self):
        report = ocr_summary([("AAAU0000000", "BBBU0000000")])
        self.assertEqual(report["iso_syntax_rate"], 1)
        self.assertEqual(report["exact_match_rate"], 0)

    def test_ctc_collapses_repeats_but_keeps_blank_separation(self):
        self.assertEqual(ctc_decode([0, 0, 2, 0, 1, 1, 2], "AB", 2), "AAB")
        self.assertEqual(ctc_decode([1, 1, 0, 1], "AB", 0), "AA")
        with self.assertRaises(ValueError):
            ctc_decode([3], "AB", 2)

    def test_prediction_csv(self):
        with tempfile.TemporaryDirectory() as local:
            path = Path(local) / "test.csv"
            path.write_text("reference,prediction\nabc,abc\n", encoding="utf-8")
            rows = manifest_rows(path, ("reference", "prediction"))
            self.assertEqual(ocr_summary(rows)["exact_match_rate"], 1)

    def test_no_samples_is_not_reported_as_zero_error(self):
        report = ocr_summary([])
        self.assertEqual(report["status"], "no_samples")
        self.assertIsNone(report["exact_match_rate"])
        self.assertIsNone(report["character_error_rate"])
        self.assertIsNone(report["iso_syntax_rate"])


if __name__ == "__main__":
    unittest.main()
