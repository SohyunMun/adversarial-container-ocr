"""일반 영문 문자열로 GPU 전용 CRNN 학습 규모 비교를 실행합니다."""

import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from evaluation import ocr_summary
from recognizer import (CRNN_INPUT_SIZE, CRNN_MAX_LENGTH, CRNN_SYMBOLS, build_crnn,
                        ctc_minimum_timesteps, load_crnn_weights)
from experiments.synthetic_text import synthetic_training_image


TRAIN_SIZES = (500, 1500, 5000)
VALIDATION_SAMPLES = 1000
TEST_SAMPLES = 1000
_WORDS = (
    "CLOUD", "RIVER", "MUSIC", "TABLE", "PAPER", "PLANT", "BRICK", "CROWN", "MOUSE", "GREEN",
    "STONE", "LIGHT", "BERRY", "SHELF", "SMILE", "TRACK", "WATER", "DREAM", "NORTH", "SOUTH",
    "WEST", "HAPPY", "QUIET", "ORANGE", "LEMON", "TIGER", "BREAD", "MANGO", "SILVER", "BOTTLE",
    "WINDOW", "FLOWER", "FOREST", "PENCIL", "PLANET", "SUMMER", "POCKET", "ROCKET", "WINTER", "MONKEY",
)
_VOWELS = "AEIOU"
_CONSONANTS = "BCDFGHJKLMNPQRSTVWXYZ"


def build_synthetic_splits(train_count=5000, validation_count=VALIDATION_SAMPLES,
                           test_count=TEST_SAMPLES, seed=43):
    """중복 문자열 없이 공통 접두 Train 크기와 고정 Validation/Test를 생성합니다."""
    counts = (train_count, validation_count, test_count)
    if any(type(count) is not int or count < 1 for count in counts):
        raise ValueError("각 데이터 분할에는 양의 정수 표본 수가 필요합니다.")
    result = {"train": [], "validation": [], "test": []}
    common_words = [word for word in _WORDS if len(word) <= CRNN_MAX_LENGTH]

    def candidate(rng):
        if rng.random() < .3:
            return rng.choice(common_words)
        length = rng.randint(3, CRNN_MAX_LENGTH - 1)
        characters = []
        for index in range(length):
            pool = _VOWELS if index % 2 else _CONSONANTS
            characters.append(rng.choice(pool))
        return "".join(characters)

    def draw(count, rng, seen):
        words = []
        while len(words) < count:
            text = candidate(rng)
            if text not in seen:
                seen.add(text)
                words.append(text)
        return words

    # 기준 Train 풀을 고정해 실험 크기에 따라 Validation/Test가 달라지지 않게 합니다.
    train_pool = draw(max(train_count, max(TRAIN_SIZES)), random.Random(seed), set())
    result["train"] = train_pool[:train_count]
    shared_seen = set(train_pool)
    result["validation"] = draw(validation_count, random.Random(seed + 1), shared_seen)
    result["test"] = draw(test_count, random.Random(seed + 2), shared_seen)
    return result


def _encode_split(words, *, split_name="train", return_manifest=False):
    width, height = CRNN_INPUT_SIZE
    images = np.empty((len(words), height, width, 1), dtype=np.uint8)
    labels = np.zeros((len(words), CRNN_MAX_LENGTH), dtype=np.float32)
    label_lengths = np.empty((len(words), 1), dtype=np.int64)
    manifest_rows = []
    for index, text in enumerate(words):
        if len(text) > CRNN_MAX_LENGTH or ctc_minimum_timesteps(text) > 93:
            raise ValueError("문자열 길이 또는 연속 문자가 CRNN CTC 시점 수를 초과합니다.")
        image = synthetic_training_image(text, index)
        images[index] = np.clip(np.rint(image * 255), 0, 255).astype(np.uint8)
        if return_manifest:
            manifest_rows.append({
                "split": split_name,
                "index": index,
                "text": text,
                "text_sha256": hashlib.sha256(text.encode("ascii")).hexdigest(),
                "image_sha256": hashlib.sha256(images[index].tobytes()).hexdigest(),
            })
        labels[index, :len(text)] = [CRNN_SYMBOLS.index(character) for character in text]
        label_lengths[index, 0] = len(text)
    input_lengths = np.full((len(words), 1), 93, dtype=np.int64)
    encoded = (images, labels, input_lengths, label_lengths)
    return (*encoded, manifest_rows) if return_manifest else encoded


def _encode_splits(splits):
    arrays, manifest_rows = {}, []
    for name, words in splits.items():
        *encoded, rows = _encode_split(words, split_name=name, return_manifest=True)
        arrays[name] = tuple(encoded)
        manifest_rows.extend(rows)
    text_hashes = [row["text_sha256"] for row in manifest_rows]
    image_hashes = [row["image_sha256"] for row in manifest_rows]
    if len(text_hashes) != len(set(text_hashes)):
        raise RuntimeError("Train, Validation, Test contain duplicate strings.")
    if len(image_hashes) != len(set(image_hashes)):
        raise RuntimeError("Train, Validation, Test contain duplicate rendered images.")
    return arrays, manifest_rows


def write_split_manifest(path, rows):
    """Write a local split manifest and return its SHA-256 for experiment metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("split", "index", "text", "text_sha256", "image_sha256")
    _write_csv(path, rows, fields)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_completed_scale_results(output_root="outputs", results_root="results"):
    """Export privacy-safe aggregates only for one complete, matched scale group."""
    output_root, results_root = Path(output_root), Path(results_root)
    runs = []
    for experiment_name in ("small", "medium", "large"):
        run_root = output_root / f"crnn-{experiment_name}"
        for config_path in sorted(run_root.glob("*/experiment_config.json")):
            config = json.loads(config_path.read_text(encoding="utf-8"))
            evaluation_path = config_path.parent / "evaluation.json"
            history_path = config_path.parent / "training_history.csv"
            if not (evaluation_path.is_file() and history_path.is_file()):
                continue
            evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
            if (config.get("status") != "completed" or evaluation.get("status") != "completed"
                    or config.get("data_kind") != "synthetic_text_images"
                    or config.get("renderer") != "opencv_hershey_fit_v1"
                    or config.get("device") != "/GPU:0"
                    or config.get("best_validation_cer") is None
                    or config.get("total_training_steps") is None
                    or not (config.get("split_manifest") or {}).get("sha256")):
                continue
            runs.append((config, evaluation, history_path))

    groups = {}
    for config, evaluation, history_path in runs:
        manifest = config.get("split_manifest") or {}
        key = (config.get("split_seed"), config.get("model_seed"), manifest.get("sha256"),
               config.get("validation_samples"), config.get("test_samples"),
               config.get("batch_size"), config.get("max_epochs"),
               config.get("early_stopping_patience"), config.get("optimizer"),
               config.get("learning_rate"))
        groups.setdefault(key, []).append((config, evaluation, history_path))
    complete_groups = [group for group in groups.values()
                       if sorted(item[0].get("train_samples") for item in group) == list(TRAIN_SIZES)
                       and len(group) == len(TRAIN_SIZES)]
    if not complete_groups:
        return None
    group = max(complete_groups, key=lambda items: max(
        item[0].get("finished_at_utc", "") for item in items
    ))
    summary_rows, history_rows, length_rows = [], [], []
    for config, evaluation, history_path in sorted(group, key=lambda item: item[0]["train_samples"]):
        test = evaluation["test"]
        summary_rows.append({
            "experiment_id": config["experiment_id"],
            "experiment": config["experiment"],
            "train_samples": config["train_samples"],
            "validation_samples": config["validation_samples"],
            "test_samples": config["test_samples"],
            "split_seed": config["split_seed"],
            "model_seed": config["model_seed"],
            "batch_size": config["batch_size"],
            "steps_per_epoch": config["steps_per_epoch"],
            "epochs_completed": config["epochs_completed"],
            "total_training_steps": config["total_training_steps"],
            "best_epoch": config["best_epoch"],
            "validation_cer": config["best_validation_cer"],
            "test_cer": test["character_error_rate"],
            "test_exact_match_rate": test["exact_match_rate"],
            "reference_characters": test["reference_characters"],
            "edit_distance": test["edit_distance"],
            "insertions": test["insertions"],
            "deletions": test["deletions"],
            "substitutions": test["substitutions"],
            "training_seconds": config["training_seconds"],
            "split_manifest_sha256": (config.get("split_manifest") or {}).get("sha256"),
            "started_at_utc": config["started_at_utc"],
        })
        with history_path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                history_rows.append({
                    "experiment": config["experiment"], "train_samples": config["train_samples"],
                    **row,
                })
        for length, metrics in evaluation["test_by_reference_length"].items():
            length_rows.append({"experiment": config["experiment"],
                                "train_samples": config["train_samples"],
                                "reference_length": length, **metrics})

    results_root.mkdir(parents=True, exist_ok=True)
    summary_fields = tuple(summary_rows[0])
    history_fields = tuple(history_rows[0]) if history_rows else (
        "experiment", "train_samples", "epoch", "training_loss", "validation_loss",
        "validation_cer", "epoch_seconds",
    )
    length_fields = tuple(length_rows[0]) if length_rows else (
        "experiment", "train_samples", "reference_length", "samples", "character_error_rate",
        "exact_match_rate", "insertions", "deletions", "substitutions",
    )
    _write_csv(results_root / "gpu_scale_summary.csv", summary_rows, summary_fields, exclusive=False)
    _write_csv(results_root / "gpu_scale_history.csv", history_rows, history_fields, exclusive=False)
    _write_csv(results_root / "gpu_scale_by_length.csv", length_rows, length_fields, exclusive=False)
    aggregate = {
        "schema_version": 1,
        "status": "completed",
        "data_kind": "synthetic_text_images",
        "comparison_group": {"model_seed": summary_rows[0]["model_seed"],
                             "split_seed": summary_rows[0]["split_seed"],
                             "split_manifest_sha256": summary_rows[0]["split_manifest_sha256"],
                             "validation_samples": summary_rows[0]["validation_samples"],
                             "test_samples": summary_rows[0]["test_samples"],
                             "batch_size": summary_rows[0]["batch_size"],
                             "max_epochs": group[0][0]["max_epochs"],
                             "early_stopping_patience": group[0][0]["early_stopping_patience"],
                             "optimizer": group[0][0]["optimizer"],
                             "learning_rate": group[0][0]["learning_rate"]},
        "experiments": summary_rows,
        "training_history": history_rows,
        "test_by_reference_length": length_rows,
    }
    (results_root / "gpu_scale_summary.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    from visualization import plot_scale_history, plot_scale_training_summary
    plot_scale_training_summary(summary_rows, results_root / "figures/gpu_scale_training.png")
    plot_scale_history(history_rows, results_root / "figures/gpu_scale_losses.png")
    return aggregate


def _unique_output(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid.uuid4().hex[:6]
    output = root / run_id
    output.mkdir(exist_ok=False)
    return run_id, output


def _gpu_stats():
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        used, total, utilization = (int(value.strip()) for value in completed.stdout.splitlines()[0].split(","))
        return {"memory_used_mib": used, "memory_total_mib": total, "utilization_pct": utilization}
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


def _as_dataset(tf, arrays, words, batch_size, shuffle, seed):
    image, labels, input_lengths, label_lengths = arrays
    dataset = tf.data.Dataset.from_tensor_slices((image, labels, input_lengths, label_lengths))

    def prepare(inputs, target, sequence_length, target_length):
        inputs = tf.cast(inputs, tf.float32) / 255.0
        return (inputs, target, sequence_length, target_length), tf.zeros((1,), dtype=tf.float32)

    if shuffle:
        dataset = dataset.shuffle(min(len(words), 4096), seed=seed, reshuffle_each_iteration=True)
    return dataset.map(prepare, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(1)


def _predict(inference, images, batch_size, tf):
    from recognizer import decode_crnn_scores

    predictions = []
    for start in range(0, len(images), batch_size):
        batch = tf.convert_to_tensor(images[start:start + batch_size], dtype=tf.float32) / 255.0
        scores = inference(batch, training=False).numpy()
        predictions.extend(decode_crnn_scores(scores, max_label_length=CRNN_MAX_LENGTH, oov_index=0))
    return predictions


def _write_csv(path, rows, fields, *, exclusive=True):
    mode = "x" if exclusive else "w"
    with path.open(mode, encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _build_experiment_config(*, run_id, experiment_name, train_size, batch_size, epochs, patience,
                             seed, inference, gpu_details, tf, keras, started_at, split_manifest=None):
    """GPU 학습 시작 전에 저장할 실행 설정을 순수 입력으로 구성합니다."""
    return {
        "schema_version": 1, "experiment_id": run_id, "data_kind": "synthetic_text_images",
        "renderer": "opencv_hershey_fit_v1", "experiment": experiment_name,
        "train_samples": train_size, "validation_samples": VALIDATION_SAMPLES,
        "test_samples": TEST_SAMPLES, "split_seed": seed, "model_seed": seed,
        "split_text_overlap": False, "split_image_overlap": False,
        "split_manifest": split_manifest,
        "alphabet": "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "input_shape": list(inference.input_shape[1:]),
        "output_shape": list(inference.output_shape[1:]), "parameter_count": int(inference.count_params()),
        "optimizer": "Adam", "learning_rate": 1e-4, "loss": "CTC",
        "batch_size": batch_size, "steps_per_epoch": (train_size + batch_size - 1) // batch_size,
        "max_epochs": epochs, "epochs_completed": 0, "early_stopping_patience": patience,
        "best_epoch": None, "stopped_early": False, "device": "/GPU:0",
        "gpu_details": gpu_details, "tensorflow_build_info": tf.sysconfig.get_build_info(),
        "training_seconds": None, "checkpoint_reload_prediction_match": None,
        "status": "running",
        "runtime": {"python": __import__("platform").python_version(), "tensorflow": tf.__version__,
                    "tf_keras": keras.__version__, "opencv": cv2.__version__, "numpy": np.__version__},
        "started_at_utc": started_at.isoformat(),
    }


def run_experiments(output_root="outputs/crnn-scale", epochs=20, batch_size=16, patience=5, seed=43,
                    train_sizes=TRAIN_SIZES):
    """GPU가 보이는 경우 세 학습 규모를 동일한 조건으로 실행합니다."""
    if type(epochs) is not int or epochs < 1 or type(batch_size) is not int or batch_size < 1:
        raise ValueError("epochs와 batch_size는 양의 정수여야 합니다.")
    if type(patience) is not int or patience < 1:
        raise ValueError("patience는 양의 정수여야 합니다.")
    if not train_sizes or any(type(size) is not int or size < 1 for size in train_sizes):
        raise ValueError("train_sizes에는 양의 정수가 하나 이상 필요합니다.")
    if tuple(sorted(set(train_sizes))) != tuple(train_sizes):
        raise ValueError("train_sizes는 중복 없는 오름차순이어야 합니다.")

    import tensorflow as tf
    import tf_keras as keras

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("GPU 규모 실험은 중단했습니다. TensorFlow에서 GPU를 찾지 못했습니다.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    splits = build_synthetic_splits(max(train_sizes), VALIDATION_SAMPLES, TEST_SAMPLES, seed)
    all_words = [word for group in splits.values() for word in group]
    if len(all_words) != len(set(all_words)):
        raise RuntimeError("Train·Validation·Test 문자열 중복이 발견되었습니다.")
    arrays, manifest_rows = _encode_splits(splits)
    output_root_path = Path(output_root)
    output_root_path.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root_path / f"split_manifest_{uuid.uuid4().hex[:8]}.csv"
    manifest_hash = write_split_manifest(manifest_path, manifest_rows)
    summaries = []

    standard_names = {500: "small", 1500: "medium", 5000: "large"}
    for train_size in train_sizes:
        experiment_name = standard_names.get(train_size, f"train-{train_size}")
        run_id, output = _unique_output(Path(output_root) / f"crnn-{experiment_name}")
        tf.keras.utils.set_random_seed(seed)
        with tf.device("/GPU:0"):
            full, inference = build_crnn()
            full.compile(
                optimizer=keras.optimizers.Adam(learning_rate=1e-4),
                loss=lambda _dummy, losses: tf.squeeze(losses, axis=-1),
            )
        checkpoint_dir = output / "checkpoints"
        checkpoint_dir.mkdir()
        best_prefix = checkpoint_dir / "best_validation"
        final_prefix = checkpoint_dir / "final"
        history = []
        best_cer, best_epoch, wait, stopped_early = float("inf"), None, 0, False
        train_words = splits["train"][:train_size]
        train_arrays = tuple(value[:train_size] for value in arrays["train"])
        train_dataset = _as_dataset(tf, train_arrays, train_words, batch_size, True, seed)
        validation_dataset = _as_dataset(tf, arrays["validation"], splits["validation"],
                                         batch_size, False, seed)
        validation_images = arrays["validation"][0]
        epoch_started = [None]

        class MetricsCallback(keras.callbacks.Callback):
            """각 에폭의 CER·정확도·장치 사용량으로 최적 체크포인트를 고릅니다."""

            def on_epoch_begin(self, epoch, logs=None):
                epoch_started[0] = time.perf_counter()

            def on_epoch_end(self, epoch, logs=None):
                nonlocal best_cer, best_epoch, wait, stopped_early
                logs = logs or {}
                predicted = _predict(inference, validation_images, batch_size, tf)
                metrics = ocr_summary(zip(splits["validation"], predicted))
                cer = metrics["character_error_rate"]
                if cer is None or not np.isfinite(cer):
                    raise RuntimeError("Validation CER를 계산할 수 없습니다.")
                logs["val_cer"] = cer
                improved = cer < best_cer
                if improved:
                    best_cer, best_epoch, wait = cer, epoch + 1, 0
                    full.save_weights(str(best_prefix))
                else:
                    wait += 1
                optimizer = self.model.optimizer
                learning_rate = float(tf.keras.backend.get_value(optimizer.learning_rate))
                try:
                    memory = tf.config.experimental.get_memory_info("GPU:0")
                except (RuntimeError, ValueError):
                    memory = {}
                smi = _gpu_stats() or {}
                history.append({
                    "epoch": epoch + 1,
                    "training_loss": float(logs["loss"]),
                    "validation_loss": float(logs["val_loss"]),
                    "validation_cer": cer,
                    "validation_exact_match_rate": metrics["exact_match_rate"],
                    "learning_rate": learning_rate,
                    "epoch_seconds": time.perf_counter() - epoch_started[0],
                    "best_checkpoint_updated": improved,
                    "gpu_memory_current_bytes": memory.get("current"),
                    "gpu_memory_peak_bytes": memory.get("peak"),
                    "nvidia_smi_memory_used_mib": smi.get("memory_used_mib"),
                    "nvidia_smi_memory_total_mib": smi.get("memory_total_mib"),
                    "nvidia_smi_utilization_pct": smi.get("utilization_pct"),
                })
                if wait >= patience:
                    stopped_early = True
                    self.model.stop_training = True

        started_at = datetime.now(timezone.utc)
        started = time.perf_counter()
        config = _build_experiment_config(
            run_id=run_id, experiment_name=experiment_name, train_size=train_size,
            batch_size=batch_size, epochs=epochs, patience=patience, seed=seed,
            inference=inference, gpu_details=tf.config.experimental.get_device_details(gpus[0]),
            tf=tf, keras=keras, started_at=started_at,
            split_manifest={"path": str(manifest_path.resolve()), "sha256": manifest_hash},
        )
        config["outputs"] = {"best_checkpoint": str(best_prefix.resolve()),
                             "final_checkpoint": str(final_prefix.resolve())}
        history_fields = ("epoch", "training_loss", "validation_loss", "validation_cer",
                          "validation_exact_match_rate", "learning_rate", "epoch_seconds",
                          "best_checkpoint_updated", "gpu_memory_current_bytes", "gpu_memory_peak_bytes",
                          "nvidia_smi_memory_used_mib", "nvidia_smi_memory_total_mib",
                          "nvidia_smi_utilization_pct")
        def write_json(filename, value):
            (output / filename).write_text(
                json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n",
                encoding="utf-8",
            )

        write_json("experiment_config.json", config)
        evaluation_path = output / "evaluation.json"
        try:
            full.fit(train_dataset, validation_data=validation_dataset, epochs=epochs, verbose=0,
                     callbacks=[MetricsCallback()])
            training_seconds = time.perf_counter() - started
            if best_epoch is None:
                raise RuntimeError("Validation 기준 최적 체크포인트를 만들지 못했습니다.")
            full.save_weights(str(final_prefix))
            full.load_weights(str(best_prefix))
            restored = load_crnn_weights(best_prefix, device="/GPU:0")
            test_images = arrays["test"][0]
            sample_count = min(10, len(test_images))
            expected_reload = _predict(inference, test_images[:sample_count], batch_size, tf)
            in_process_reload = [
                restored(test_images[index:index + 1].astype(np.float32) / 255.0) == expected_reload[index]
                for index in range(sample_count)
            ]
            if not all(in_process_reload):
                raise RuntimeError("Best checkpoint reload changed predictions in the training process.")

            test_evaluation_path = output / "test_evaluation.json"
            command = [sys.executable, "-m", "experiments.evaluate_scale_checkpoint",
                       "--checkpoint", str(best_prefix), "--seed", str(seed),
                       "--batch-size", str(batch_size), "--output", str(test_evaluation_path)]
            subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                           check=True, capture_output=True, text=True)
            test_evaluation = json.loads(test_evaluation_path.read_text(encoding="utf-8"))
            test_predictions = [row["prediction"] for row in test_evaluation["test_predictions"]]
            if test_predictions[:sample_count] != expected_reload:
                raise RuntimeError("Separate-process checkpoint inference did not reproduce predictions.")
            test_metrics = test_evaluation["test"]
            reload_check = True

            config.update({
                "status": "completed", "training_seconds": training_seconds,
                "checkpoint_reload_prediction_match": reload_check,
                "checkpoint_bytes": sum(path.stat().st_size for path in checkpoint_dir.iterdir() if path.is_file()),
                "epochs_completed": len(history), "best_epoch": best_epoch,
                "best_validation_cer": best_cer,
                "total_training_steps": config["steps_per_epoch"] * len(history),
                "stopped_early": stopped_early,
                "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            evaluation = {
                "status": "completed", "experiment_id": run_id, "data_kind": "synthetic_text_images",
                "best_epoch": best_epoch, "test": test_metrics,
                "test_by_reference_length": test_metrics["by_reference_length"],
                "test_predictions": [{"reference": expected, "prediction": actual}
                                     for expected, actual in zip(splits["test"], test_predictions)],
            }
            write_json("evaluation.json", evaluation)
            recognition_rows = [
                {"scope": "test_by_length", "reference_length": length, **metrics}
                for length, metrics in test_metrics["by_reference_length"].items()
            ]
            recognition_rows.append({"scope": "test", **test_metrics})
            _write_csv(output / "recognition_metrics.csv", recognition_rows,
                       ("scope", "reference_length", "status", "samples", "exact_match_rate", "character_error_rate",
                        "reference_characters", "edit_distance", "insertions", "deletions", "substitutions"))
            summaries.append({
                "experiment": experiment_name, "train_samples": train_size,
                "steps_per_epoch": config["steps_per_epoch"], "epochs_completed": len(history),
                "best_epoch": best_epoch, "training_seconds": training_seconds,
                "validation_cer": best_cer,
                "test_cer": test_metrics["character_error_rate"],
                "test_exact_match_rate": test_metrics["exact_match_rate"], "test_samples": test_metrics["samples"],
                "output_dir": str(output.resolve()),
            })
        except Exception as error:
            config.update({
                "status": "failed", "training_seconds": time.perf_counter() - started,
                "epochs_completed": len(history), "best_epoch": best_epoch,
                "stopped_early": stopped_early, "error_type": type(error).__name__,
                "error_message": str(error), "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            })
            write_json("evaluation.json", {
                "status": "failed", "experiment_id": run_id, "data_kind": "synthetic_text_images",
                "best_epoch": best_epoch, "error_type": type(error).__name__, "error_message": str(error),
            })
            raise
        finally:
            config.setdefault("epochs_completed", len(history))
            write_json("experiment_config.json", config)
            if history:
                _write_csv(output / "training_history.csv", history, history_fields)
    export_completed_scale_results(output_root=output_root)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--sizes", default="500,1500,5000", help="Small, medium, large 학습 표본 수")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=43)
    args = parser.parse_args()
    sizes = tuple(int(value.strip()) for value in args.sizes.split(","))
    summaries = run_experiments(args.output, args.epochs, args.batch_size, args.patience, args.seed, sizes)
    print(json.dumps(summaries, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
