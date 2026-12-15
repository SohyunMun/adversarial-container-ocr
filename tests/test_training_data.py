import csv
import json
import unittest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from datetime import datetime, timezone

from experiments.scale_training import (_build_experiment_config, _encode_splits, build_synthetic_splits,
                                        export_completed_scale_results, run_experiments, write_split_manifest)
from experiments.synthetic_text import synthetic_training_image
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

    def test_gpu_experiment_config_is_created_before_training_without_gpu_runtime(self):
        inference = SimpleNamespace(input_shape=(None, 375, 75, 1), output_shape=(None, 93, 38),
                                    count_params=lambda: 459494)
        tf = SimpleNamespace(__version__="2.20.0", sysconfig=SimpleNamespace(get_build_info=lambda: {}))
        keras = SimpleNamespace(__version__="2.20.1")
        started_at = datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc)

        config = _build_experiment_config(
            run_id="fixture", experiment_name="small", train_size=500, batch_size=16,
            epochs=20, patience=5, seed=43, inference=inference, gpu_details={"name": "fixture"},
            tf=tf, keras=keras, started_at=started_at,
        )

        self.assertEqual(config["started_at_utc"], started_at.isoformat())
        self.assertEqual(config["steps_per_epoch"], 32)
        self.assertEqual(config["status"], "running")

    def test_gpu_runtime_probe_requires_an_actual_optimizer_weight_update(self):
        import numpy as np
        from scripts.verify_gpu_runtime import _changed_weight_count

        before = [np.array([1.0, 2.0]), np.array([3.0])]
        after = [np.array([1.0, 1.9]), np.array([3.0])]
        self.assertEqual(_changed_weight_count(before, after), 1)
        with self.assertRaises(ValueError):
            _changed_weight_count(before, after[:1])

    def test_scale_renderer_fits_long_strings_and_varies_general_fonts(self):
        text = "ABCDEFGHIJK"
        first = synthetic_training_image(text, 0)
        second = synthetic_training_image(text, 1)
        self.assertEqual(first.shape, (375, 75, 1))
        self.assertLess(first.min(), 1.0)
        self.assertLess(second.min(), 1.0)
        self.assertFalse((first == second).all())

    def test_local_split_manifest_records_disjoint_text_and_image_hashes(self):
        splits = {"train": ["CLOUD", "RIVER"],
                  "validation": ["MUSIC"], "test": ["TABLE"]}
        arrays, rows = _encode_splits(splits)
        self.assertEqual(set(arrays), set(splits))
        self.assertEqual(len({row["text_sha256"] for row in rows}), len(rows))
        self.assertEqual(len({row["image_sha256"] for row in rows}), len(rows))
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "split_manifest.csv"
            digest = write_split_manifest(path, rows)
            self.assertEqual(len(digest), 64)
            content = path.read_text(encoding="utf-8")
            self.assertIn("image_sha256", content.splitlines()[0])
            self.assertEqual(len(content.splitlines()), len(rows) + 1)

    def test_completed_scale_aggregates_require_and_export_a_matched_group(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output_root, results_root = root / "outputs", root / "results"
            for name, size in (("small", 500), ("medium", 1500), ("large", 5000)):
                run = output_root / f"crnn-{name}" / f"run-{size}"
                run.mkdir(parents=True)
                config = {
                    "status": "completed", "data_kind": "synthetic_text_images",
                    "renderer": "opencv_hershey_fit_v1", "device": "/GPU:0",
                    "model_seed": 43, "split_seed": 43,
                    "split_manifest": {"sha256": "a" * 64}, "validation_samples": 1000,
                    "test_samples": 1000, "batch_size": 16, "max_epochs": 20,
                    "early_stopping_patience": 5, "optimizer": "Adam", "learning_rate": 1e-4,
                    "experiment_id": f"run-{size}", "experiment": name, "train_samples": size,
                    "steps_per_epoch": size // 16 + (size % 16 > 0), "epochs_completed": 2,
                    "total_training_steps": 2 * (size // 16 + (size % 16 > 0)),
                    "best_epoch": 2, "best_validation_cer": .5,
                    "training_seconds": 12.0, "started_at_utc": "2026-01-01T00:00:00+00:00",
                    "finished_at_utc": "2026-01-01T00:01:00+00:00",
                }
                test_metrics = {
                    "character_error_rate": .6, "exact_match_rate": .2,
                    "reference_characters": 5000, "edit_distance": 3000,
                    "insertions": 10, "deletions": 20, "substitutions": 2970,
                }
                evaluation = {"status": "completed", "test": test_metrics,
                              "test_by_reference_length": {"5": {"samples": 100,
                                  "character_error_rate": .6, "exact_match_rate": .2,
                                  "insertions": 1, "deletions": 2, "substitutions": 297}},
                              "test_predictions": []}
                (run / "experiment_config.json").write_text(json.dumps(config), encoding="utf-8")
                (run / "evaluation.json").write_text(json.dumps(evaluation), encoding="utf-8")
                with (run / "training_history.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=("epoch", "training_loss", "validation_loss",
                                                                 "validation_cer"), lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(({"epoch": 1, "training_loss": .9, "validation_loss": .8,
                                       "validation_cer": .7},
                                      {"epoch": 2, "training_loss": .7, "validation_loss": .6,
                                       "validation_cer": .5}))

            aggregate = export_completed_scale_results(output_root, results_root)

            self.assertEqual(aggregate["status"], "completed")
            self.assertEqual([row["train_samples"] for row in aggregate["experiments"]], [500, 1500, 5000])
            for name in ("gpu_scale_summary.csv", "gpu_scale_history.csv",
                         "gpu_scale_by_length.csv", "gpu_scale_summary.json",
                         "figures/gpu_scale_training.png", "figures/gpu_scale_losses.png"):
                self.assertTrue((results_root / name).is_file(), name)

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
