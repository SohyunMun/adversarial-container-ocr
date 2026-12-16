import csv
import hashlib
import tempfile
import unittest
from pathlib import Path

from analysis import synthetic, write_csv
from visualization import plot_robustness_results


ROOT = Path(__file__).resolve().parents[1]
PROTECTED_RESULTS = {
    "results/paper_results.csv": "CDCA09C0CC61856C7F3E7FFF3A79C586517E43AA3569C38C638F147FBFFCF0F7",
    "results/jsma_timing_summary.csv": "A925D77BAD2455DD8BE41B3C618A8965694ADBA30BB658AF1B5473791293A8CE",
    "results/figures/paper_comparison.svg": "F4A1D0EC20CACDBBAE7F17514AEB4FFFB87AD3155AFC64C597A3EBAA7F83DA45",
    "results/recognition_metrics.csv": "E494D4536B2753798BB3FB92BDAFFCCA242F9D2AEC78A798FC296AA93536675B",
    "results/ocr_report.json": "81EC165710A3A50084F65FFC3FD2350EF79901283E1F5D96F20C7C261CA9F191",
}


class PreservedResultsTests(unittest.TestCase):
    def test_published_and_original_aggregate_files_keep_their_hashes(self):
        for relative, expected in PROTECTED_RESULTS.items():
            with self.subTest(path=relative):
                # Git preserves LF blobs; normalize Windows checkout CRLF before comparing.
                data = (ROOT / relative).read_bytes().replace(b"\r\n", b"\n")
                actual = hashlib.sha256(data).hexdigest().upper()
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

    def test_published_robustness_graph_is_generated_from_result_csvs(self):
        with tempfile.TemporaryDirectory() as directory:
            figure = Path(directory) / "published_results.png"
            created = plot_robustness_results(
                ROOT / "results/paper_results.csv",
                ROOT / "results/jsma_timing_summary.csv",
                figure,
            )
            self.assertEqual(created, figure)
            self.assertGreater(figure.stat().st_size, 0)
            self.assertEqual(figure.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")


if __name__ == "__main__":
    unittest.main()
