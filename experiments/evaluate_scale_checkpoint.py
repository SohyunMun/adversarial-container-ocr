"""Evaluate a selected CRNN checkpoint in a fresh TensorFlow process."""

import argparse
import json
from pathlib import Path

from evaluation import ocr_summary
from experiments.scale_training import _encode_split, build_synthetic_splits
from recognizer import CRNN_MAX_LENGTH, build_crnn, decode_crnn_scores


def evaluate_checkpoint(checkpoint, seed=43, batch_size=16, output=None):
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        raise RuntimeError("Separate checkpoint evaluation requires a TensorFlow GPU runtime.")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    splits = build_synthetic_splits(seed=seed)
    images = _encode_split(splits["test"], split_name="test")[0]
    with tf.device("/GPU:0"):
        full, inference = build_crnn()
        status = full.load_weights(str(checkpoint))
        if status is not None and hasattr(status, "assert_existing_objects_matched"):
            status.assert_existing_objects_matched()
        predictions = []
        for start in range(0, len(images), batch_size):
            batch = tf.convert_to_tensor(images[start:start + batch_size], dtype=tf.float32) / 255.0
            scores = inference(batch, training=False).numpy()
            predictions.extend(decode_crnn_scores(
                scores, max_label_length=CRNN_MAX_LENGTH, oov_index=0,
            ))

    metrics = ocr_summary(zip(splits["test"], predictions))
    report = {
        "status": "completed",
        "data_kind": "synthetic_text_images",
        "evaluation_process": "separate_process",
        "seed": seed,
        "test_samples": len(splits["test"]),
        "test": metrics,
        "test_predictions": [{"reference": truth, "prediction": prediction}
                             for truth, prediction in zip(splits["test"], predictions)],
    }
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                        encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be a positive integer.")
    result = evaluate_checkpoint(args.checkpoint, args.seed, args.batch_size, args.output)
    print(json.dumps({"status": result["status"], "test": result["test"]},
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
