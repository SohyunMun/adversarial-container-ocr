import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from analysis import synthetic, write_csv


ROOT = Path(__file__).resolve().parents[1]
PROTECTED_RESULTS = {
    "results/paper_results.csv": "C8EEC44BFA3D7A0114B69D6C1D9073833E395ADC6F4C7484E7ACAB4CBA373AB6",
    "results/jsma_timing_summary.csv": "311998EA1885769392B14636B261F1BD34B2843A020436AF9D3435BE0EB4AA80",
    "results/figures/paper_comparison.svg": "70B97E22CBEAF525B78C38D259CEAC341BE76803041C9CFDB85D3BDE26C1486C",
    "results/recognition_metrics.csv": "932BC2689BC542F7086CFC86F037D773BF045FC6E4FA1D59C9A085601BAF99D2",
    "results/ocr_report.json": "04D65564C3187E81ADDC27CDE684D38CDC8AC96A7A91C0693642B70686FBC11C",
}


class PreservedResultsTests(unittest.TestCase):
    def test_published_and_original_aggregate_files_keep_their_hashes(self):
        for relative, expected in PROTECTED_RESULTS.items():
            with self.subTest(path=relative):
                actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest().upper()
                self.assertEqual(actual, expected)

    def test_synthetic_metrics_recalculate_to_the_shared_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            generated = Path(directory) / "recognition_metrics.csv"
            write_csv(synthetic(43), generated)
            with (ROOT / "results/recognition_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
                stored_rows = list(csv.reader(stream))
            with generated.open(encoding="utf-8-sig", newline="") as stream:
                generated_rows = list(csv.reader(stream))
            self.assertEqual(generated_rows, stored_rows)


if __name__ == "__main__":
    unittest.main()
