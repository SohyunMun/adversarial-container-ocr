import unittest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from experiments.scale_training import build_synthetic_splits, run_experiments
from recognizer import CRNN_MAX_LENGTH, ctc_minimum_timesteps
from visualization import plot_scale_comparison


class SyntheticTrainingDataTests(unittest.TestCase):
    def test_scale_split_strings_are_unique_fixed_length_and_seeded(self):
        first = build_synthetic_splits(120, 32, 32, seed=43)
        second = build_synthetic_splits(120, 32, 32, seed=43)
        self.assertEqual(first, second)
        self.assertEqual(len(first["train"]), 120)
        self.assertEqual(len(first["validation"]), 32)
        self.assertEqual(len(first["test"]), 32)
        all_text = [word for group in first.values() for word in group]
        self.assertEqual(len(all_text), len(set(all_text)))
        self.assertTrue(all(3 <= len(word) <= CRNN_MAX_LENGTH for word in all_text))
        self.assertTrue(all(word.isalpha() and word.isupper() for word in all_text))

    def test_training_scales_share_validation_test_and_nested_training_prefixes(self):
        small = build_synthetic_splits(500, 40, 40, seed=43)
        large = build_synthetic_splits(1500, 40, 40, seed=43)
        self.assertEqual(small["train"], large["train"][:500])
        self.assertEqual(small["validation"], large["validation"])
        self.assertEqual(small["test"], large["test"])

    def test_scale_training_stops_without_gpu_before_creating_output(self):
        fake_tensorflow = SimpleNamespace(config=SimpleNamespace(list_physical_devices=lambda _: []))
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "outputs"
            with patch.dict(sys.modules, {"tensorflow": fake_tensorflow, "tf_keras": object()}):
                with self.assertRaisesRegex(RuntimeError, "GPU"):
                    run_experiments(output_root=output, train_sizes=(500,))
            self.assertFalse(output.exists())

    def test_ctc_alignment_accounts_for_adjacent_repeated_characters(self):
        self.assertEqual(ctc_minimum_timesteps("CLOUD"), 5)
        self.assertEqual(ctc_minimum_timesteps("BOOK"), 5)
        with self.assertRaises(ValueError):
            ctc_minimum_timesteps("")

    def test_scale_comparison_accepts_only_actual_complete_metrics(self):
        rows = [{"train_samples": 500, "test_cer": .7, "test_exact_match_rate": .1,
                 "training_seconds": 60, "started_at_utc": "2026-01-01T00:00:00+00:00"}]
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "scale.png"
            plot_scale_comparison(rows, output)
            self.assertTrue(output.is_file())
            with self.assertRaises(ValueError):
                plot_scale_comparison([{**rows[0], "test_cer": None}], output)


if __name__ == "__main__":
    unittest.main()
