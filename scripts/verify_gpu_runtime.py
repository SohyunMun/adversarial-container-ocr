"""WSL2의 TensorFlow GPU 연산, CTC 학습 단계, 체크포인트와 CPU/GPU 시간을 확인합니다."""

import argparse
import json
import platform
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recognizer import CRNN_INPUT_SIZE, CRNN_MAX_LENGTH, CRNN_SYMBOLS, build_crnn, load_crnn_weights
from experiments.synthetic_text import synthetic_image


def _gpu_stats():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        name, used, total, utilization = (field.strip() for field in result.stdout.splitlines()[0].split(","))
        return {"name": name, "memory_used_mib": int(used), "memory_total_mib": int(total),
                "utilization_pct": int(utilization)}
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return None


def _batch(batch_size):
    words = [("CLOUD", "RIVER", "MUSIC", "TABLE", "PAPER", "PLANT", "BRICK", "CROWN",
              "MOUSE", "GREEN", "STONE", "LIGHT", "BERRY", "SHELF", "SMILE", "TRACK")[index % 16]
             for index in range(batch_size)]
    images = np.stack([synthetic_image(text, index) for index, text in enumerate(words)])
    labels = np.zeros((batch_size, CRNN_MAX_LENGTH), dtype=np.float32)
    lengths = np.empty((batch_size, 1), dtype=np.int64)
    for index, word in enumerate(words):
        labels[index, :len(word)] = [CRNN_SYMBOLS.index(character) for character in word]
        lengths[index, 0] = len(word)
    return images.astype(np.float32), labels, np.full((batch_size, 1), 93, dtype=np.int64), lengths


def _benchmark(tf, keras, device, arrays, iterations):
    images, labels, input_lengths, label_lengths = arrays
    tf.keras.utils.set_random_seed(43)
    with tf.device(device):
        model, inference = build_crnn()
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4),
                      loss=lambda _dummy, losses: tf.squeeze(losses, axis=-1))
        targets = np.zeros((len(images), 1), dtype=np.float32)
        model.train_on_batch([images, labels, input_lengths, label_lengths], targets)
        elapsed = []
        for _ in range(iterations):
            started = time.perf_counter()
            model.train_on_batch([images, labels, input_lengths, label_lengths], targets)
            elapsed.append(time.perf_counter() - started)
        output = inference(images[:1], training=False)
    seconds = sum(elapsed) / len(elapsed)
    return {"device_requested": device, "batch_size": len(images), "measured_steps": iterations,
            "mean_batch_seconds": seconds, "samples_per_second": len(images) / seconds,
            "output_shape": list(output.shape), "output_device": output.device,
            "parameters": int(inference.count_params())}


def _changed_weight_count(before, after):
    if len(before) != len(after):
        raise ValueError("Before/after weight lists must have equal length.")
    return sum(not np.array_equal(previous, current)
               for previous, current in zip(before, after))


def run(output_root="outputs/gpu-runtime-validation", batch_size=16, iterations=3):
    import tensorflow as tf
    import tf_keras as keras

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("TensorFlow에서 GPU를 찾지 못했습니다. WSL2 GPU 실행 환경을 확인하세요.")
    if type(batch_size) is not int or batch_size < 1 or type(iterations) is not int or iterations < 1:
        raise ValueError("batch_size와 iterations는 양의 정수여야 합니다.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    before = _gpu_stats()
    rng = np.random.default_rng(43)
    with tf.device("/GPU:0"):
        left = tf.constant(rng.normal(size=(128, 128)).astype(np.float32))
        right = tf.constant(rng.normal(size=(128, 128)).astype(np.float32))
        probe = tf.linalg.matmul(left, right)
    if "/DEVICE:GPU:0" not in probe.device.upper():
        raise RuntimeError(f"TensorFlow matmul이 GPU에서 실행되지 않았습니다: {probe.device}")

    arrays = _batch(batch_size)
    with tf.device("/GPU:0"):
        training_graph, inference = build_crnn()
        optimizer = keras.optimizers.Adam(learning_rate=1e-4)
        with tf.GradientTape() as tape:
            loss = training_graph(arrays, training=True)
            mean_loss = tf.reduce_mean(loss)
        gradients = tape.gradient(mean_loss, training_graph.trainable_variables)
        if not gradients or any(gradient is None for gradient in gradients):
            raise RuntimeError("CTC 학습 그래프의 역전파 gradient가 누락되었습니다.")
        loss_device = mean_loss.device
        gradient_devices = sorted({gradient.device for gradient in gradients if gradient is not None})
        gradient_norm = float(tf.linalg.global_norm(gradients).numpy())
        weights_before = [variable.numpy().copy() for variable in training_graph.trainable_variables]
        optimizer.apply_gradients(zip(gradients, training_graph.trainable_variables))
        changed_weight_count = _changed_weight_count(
            weights_before, [variable.numpy() for variable in training_graph.trainable_variables],
        )
        if changed_weight_count == 0:
            raise RuntimeError("CTC optimizer step did not change any CRNN trainable weight.")
        scores_tensor = inference(arrays[0][:1], training=False)
        score_device = scores_tensor.device
    if ("/DEVICE:GPU:0" not in score_device.upper()
            or "/DEVICE:GPU:0" not in loss_device.upper()
            or not any("/DEVICE:GPU:0" in device.upper() for device in gradient_devices)
            or gradient_norm <= 0):
        raise RuntimeError("CRNN forward 또는 역전파가 GPU에서 실행되지 않았습니다.")

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ") + "-" + uuid.uuid4().hex[:6]
    output = root / run_id
    output.mkdir(exist_ok=False)
    checkpoint = output / "synthetic_checkpoint"
    training_graph.save_weights(str(checkpoint))
    recognize = load_crnn_weights(checkpoint, device="/GPU:0")
    restored_prediction = recognize(arrays[0][:1])
    from recognizer import decode_crnn_scores
    before_reload_prediction = decode_crnn_scores(scores_tensor.numpy(), max_label_length=CRNN_MAX_LENGTH,
                                                  oov_index=0)[0]
    if restored_prediction != before_reload_prediction:
        raise RuntimeError("TensorFlow GPU 체크포인트 재로딩 후 CRNN 예측이 일치하지 않습니다.")

    cpu = _benchmark(tf, keras, "/CPU:0", arrays, iterations)
    gpu = _benchmark(tf, keras, "/GPU:0", arrays, iterations)
    after = _gpu_stats()
    memory = tf.config.experimental.get_memory_info("GPU:0")
    report = {
        "status": "completed", "experiment_id": run_id, "data_kind": "synthetic_text_images",
        "model_scope": "generic CRNN GPU runtime verification; not existing research weights",
        "runtime": {"python": platform.python_version(), "tensorflow": tf.__version__,
                    "tf_keras": keras.__version__, "tensorflow_build_info": tf.sysconfig.get_build_info()},
        "gpu_devices": [tf.config.experimental.get_device_details(device) for device in gpus],
        "nvidia_smi_before": before, "nvidia_smi_after": after,
        "gpu_memory_current_bytes": memory["current"], "gpu_memory_peak_bytes": memory["peak"],
        "ctc_loss": float(mean_loss.numpy()), "gradient_global_norm": gradient_norm,
        "weight_update_verified": True, "changed_trainable_weight_count": changed_weight_count,
        "ctc_loss_device": loss_device, "gradient_devices": gradient_devices,
        "crnn_forward_device": score_device, "synthetic_checkpoint_reload_prediction": restored_prediction,
        "input_shape": list(arrays[0].shape), "output_shape": list(scores_tensor.shape),
        "parameter_count": int(inference.count_params()), "benchmarks": {"cpu": cpu, "gpu": gpu},
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_prefix": str(checkpoint.resolve()),
    }
    (output / "gpu_runtime_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/gpu-runtime-validation"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    result = run(args.output, args.batch_size, args.iterations)
    print(json.dumps({key: result[key] for key in (
        "status", "gpu_devices", "ctc_loss", "gradient_global_norm", "weight_update_verified",
        "changed_trainable_weight_count", "gpu_memory_peak_bytes", "benchmarks",
    )}, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
