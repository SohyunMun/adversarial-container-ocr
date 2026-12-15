"""일반 영문 단어 영상으로 CRNN 학습과 평가를 실행합니다."""

import argparse
import json
import platform
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from evaluation import ocr_summary
from recognizer import (CRNN_INPUT_SIZE, CRNN_MAX_LENGTH, CRNN_SYMBOLS, build_crnn,
                        ctc_minimum_timesteps, decode_crnn_scores)


SPLITS = {
    "train": ("CLOUD", "RIVER", "MUSIC", "TABLE", "PAPER", "PLANT", "BRICK", "CROWN",
              "MOUSE", "GREEN", "STONE", "LIGHT", "BERRY", "SHELF", "SMILE", "TRACK",
              "WATER", "DREAM", "NORTH", "SOUTH", "WEST", "HAPPY", "QUIET", "ORANGE"),
    "validation": ("LEMON", "TIGER", "BREAD", "MANGO", "SILVER", "BOTTLE", "WINDOW", "FLOWER"),
    "test": ("FOREST", "PENCIL", "PLANET", "SUMMER", "POCKET", "ROCKET", "WINTER", "MONKEY"),
}


def synthetic_image(text, sample_index=0):
    """일반 단어를 인쇄한 뒤 CRNN 입력 규격의 회색조 배열로 만듭니다."""
    if not isinstance(text, str) or not text or len(text) > CRNN_MAX_LENGTH:
        raise ValueError(f"문자열은 1~{CRNN_MAX_LENGTH}자여야 합니다.")
    if any(character not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" for character in text):
        raise ValueError("합성 OCR 예제는 대문자 영문 단어만 사용합니다.")
    width, height = CRNN_INPUT_SIZE
    canvas_width, canvas_height = 340, 64
    canvas = np.full((canvas_height, canvas_width), 255, dtype=np.uint8)
    scale = (1.05, 1.15, 1.25)[sample_index % 3]
    thickness = 2 + (sample_index % 2)
    (text_width, text_height), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness,
    )
    x = max(3, (canvas_width - text_width) // 2)
    y = max(text_height + 2, (canvas_height + text_height - baseline) // 2)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 0, thickness, cv2.LINE_AA)
    vertical = cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE)
    resized = cv2.resize(vertical, (width, height), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)[..., None] / 255.0


def synthetic_training_image(text, sample_index=0):
    """Fit a varied built-in Hershey rendering into the CRNN input canvas."""
    if not isinstance(text, str) or not text or len(text) > CRNN_MAX_LENGTH:
        raise ValueError(f"Text must contain 1 to {CRNN_MAX_LENGTH} characters.")
    if any(character not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" for character in text):
        raise ValueError("Synthetic OCR training accepts uppercase A-Z only.")

    width, height = CRNN_INPUT_SIZE
    canvas_width, canvas_height, margin = 340, 64, 5
    canvas = np.full((canvas_height, canvas_width), 255, dtype=np.uint8)
    fonts = (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
             cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX,
             cv2.FONT_HERSHEY_COMPLEX_SMALL, cv2.FONT_HERSHEY_PLAIN)
    font = fonts[sample_index % len(fonts)]
    thickness = 1 + (sample_index // len(fonts)) % 3
    scale = (0.85, 1.0, 1.15, 1.3)[sample_index % 4]
    max_text_width = canvas_width - 2 * margin
    max_text_height = canvas_height - 2 * margin

    while True:
        (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
        if text_width <= max_text_width and text_height + baseline <= max_text_height:
            break
        scale *= 0.95
        if scale < 0.12:
            raise ValueError("Text cannot fit inside the synthetic training canvas.")

    x = (canvas_width - text_width) // 2
    y = (canvas_height - text_height - baseline) // 2 + text_height
    if x < margin or x + text_width > canvas_width - margin or y - text_height < margin:
        raise RuntimeError("Text renderer produced a clipped training sample.")
    cv2.putText(canvas, text, (x, y), font, scale, 0, thickness, cv2.LINE_AA)
    vertical = cv2.rotate(canvas, cv2.ROTATE_90_CLOCKWISE)
    resized = cv2.resize(vertical, (width, height), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)[..., None] / 255.0


def _encode(words):
    features = np.stack([synthetic_image(word, index) for index, word in enumerate(words)])
    labels = np.zeros((len(words), CRNN_MAX_LENGTH), dtype=np.float32)
    lengths = np.empty((len(words), 1), dtype=np.int64)
    for index, word in enumerate(words):
        if len(word) > CRNN_MAX_LENGTH:
            raise ValueError("문자열 길이가 CRNN_MAX_LENGTH를 초과합니다.")
        if ctc_minimum_timesteps(word) > 93:
            raise ValueError("CTC 출력 시점이 정답 문자열 정렬에 부족합니다.")
        labels[index, :len(word)] = [CRNN_SYMBOLS.index(character) for character in word]
        lengths[index, 0] = len(word)
    input_lengths = np.full((len(words), 1), 93, dtype=np.int64)
    return features, labels, input_lengths, lengths


def _decode(model, words):
    images, _, _, _ = _encode(words)
    scores = model(images, training=False).numpy()
    return decode_crnn_scores(scores, max_label_length=CRNN_MAX_LENGTH, oov_index=0)


def _unique_output(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid.uuid4().hex[:6]
    target = root / run_id
    target.mkdir(exist_ok=False)
    return run_id, target


def _configure_device(tf, requested):
    """TensorFlow GPU를 확인하고 memory growth를 적용합니다."""
    if requested not in ("auto", "cpu", "gpu"):
        raise ValueError("device는 auto, cpu 또는 gpu여야 합니다.")
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    if requested == "gpu" and not gpus:
        raise RuntimeError("TensorFlow에서 GPU를 찾지 못했습니다.")
    use_gpu = bool(gpus) and requested != "cpu"
    return ("/GPU:0" if use_gpu else "/CPU:0"), gpus


def _nvidia_smi_stats():
    """GPU 메모리와 사용률을 조회하고 지원되지 않으면 None을 반환합니다."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        used, utilization = (int(value.strip()) for value in result.stdout.splitlines()[0].split(","))
        return {"memory_used_mib": used, "utilization_pct": utilization}
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


def run_training(output_root="outputs/synthetic_training", epochs=2, batch_size=8, seed=43,
                 device="auto"):
    """서로 겹치지 않는 일반 단어 분할로 소규모 CTC 학습을 수행합니다."""
    if type(epochs) is not int or not 1 <= epochs <= 10:
        raise ValueError("epochs는 1~10 사이여야 합니다.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size는 양의 정수여야 합니다.")
    all_words = [word for words in SPLITS.values() for word in words]
    if len(all_words) != len(set(all_words)):
        raise ValueError("Train, Validation, Test 표본 문자열은 서로 달라야 합니다.")

    import tensorflow as tf
    import tf_keras as keras

    selected_device, physical_gpus = _configure_device(tf, device)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    run_id, output = _unique_output(output_root)
    data = {name: _encode(words) for name, words in SPLITS.items()}
    with tf.device(selected_device):
        full, inference = build_crnn()
        full.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-4),
            loss=lambda _dummy, losses: tf.squeeze(losses, axis=-1),
        )
    checkpoint = output / "best_validation"
    history = {"loss": [], "val_loss": [], "val_cer": []}
    best_validation_cer = float("inf")
    start = time.perf_counter()

    class ValidationTracker(keras.callbacks.Callback):
        """매 epoch 검증 CER를 기록하고 가장 낮은 검증 체크포인트를 보존합니다."""

        def on_epoch_end(self, epoch, logs=None):
            nonlocal best_validation_cer
            logs = logs or {}
            validation_words = SPLITS["validation"]
            predicted = _decode(inference, validation_words)
            cer = ocr_summary(zip(validation_words, predicted))["character_error_rate"]
            loss = float(logs.get("loss"))
            validation_loss = float(logs.get("val_loss"))
            history["loss"].append(loss)
            history["val_loss"].append(validation_loss)
            history["val_cer"].append(cer)
            if cer < best_validation_cer:
                best_validation_cer = cer
                full.save_weights(str(checkpoint))

    train = data["train"]
    validation = data["validation"]
    dummy_train = np.zeros((len(SPLITS["train"],), 1), dtype=np.float32)
    dummy_validation = np.zeros((len(SPLITS["validation"],), 1), dtype=np.float32)
    full.fit(
        [*train], dummy_train,
        validation_data=([*validation], dummy_validation),
        batch_size=batch_size, epochs=epochs, shuffle=True, verbose=0,
        callbacks=[ValidationTracker()],
    )
    full.load_weights(str(checkpoint))
    test_words = SPLITS["test"]
    test_predictions = _decode(inference, test_words)
    test_metrics = ocr_summary(zip(test_words, test_predictions))
    elapsed = time.perf_counter() - start
    report = {
        "schema_version": 1,
        "experiment_id": run_id,
        "data_kind": "synthetic_text_images",
        "status": "completed",
        "split_sizes": {name: len(words) for name, words in SPLITS.items()},
        "split_text_overlap": False,
        "alphabet": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        "input_shape": list(inference.input_shape[1:]),
        "output_shape": list(inference.output_shape[1:]),
        "epochs_requested": epochs,
        "epochs_completed": len(history["loss"]),
        "batch_size": batch_size,
        "seed": seed,
        "parameter_count": int(inference.count_params()),
        "device": selected_device,
        "gpu_devices": [device.name for device in physical_gpus],
        "gpu_memory": (tf.config.experimental.get_memory_info("GPU:0")
                       if selected_device == "/GPU:0" else None),
        "nvidia_smi": _nvidia_smi_stats() if selected_device == "/GPU:0" else None,
        "training_seconds": elapsed,
        "training_loss": history["loss"],
        "validation_loss": history["val_loss"],
        "validation_cer": history["val_cer"],
        "selected_validation_cer": best_validation_cer,
        "test": {key: value for key, value in test_metrics.items() if key != "by_reference_length"},
        "test_by_reference_length": test_metrics["by_reference_length"],
        "test_predictions": [{"reference": truth, "prediction": prediction}
                             for truth, prediction in zip(test_words, test_predictions)],
        "runtime": {"python": platform.python_version(), "tensorflow": tf.__version__,
                    "opencv": cv2.__version__, "numpy": np.__version__},
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "outputs": {"checkpoint_prefix": str(checkpoint.resolve())},
    }
    (output / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/synthetic_training"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    args = parser.parse_args()
    report = run_training(args.output, args.epochs, args.batch_size, args.seed, args.device)
    print(json.dumps({key: report[key] for key in (
        "experiment_id", "data_kind", "split_sizes", "epochs_completed", "training_seconds", "test",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
