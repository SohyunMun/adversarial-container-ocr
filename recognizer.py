"""CRNN 모델과 CTC 디코딩, TensorFlow 모델 로딩."""

import json
from pathlib import Path

ORIGINAL_SYMBOLS = "[UNK]", *"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", "_"
ORIGINAL_SIZE = (75, 375)
ORIGINAL_MAX_LENGTH = 11


def ctc_decode(indices, alphabet, blank_index):
    if not 0 <= blank_index <= len(alphabet):
        raise ValueError("The CTC blank index is outside the output alphabet.")
    symbols = list(alphabet)
    symbols.insert(blank_index, "")
    prior = None
    result = []
    for index in indices:
        if not 0 <= index < len(symbols):
            raise ValueError("Class index is outside the supplied CTC alphabet.")
        if index != prior:
            result.append(symbols[index])
        prior = index
    return "".join(result)


def decode_original(scores):
    import numpy as np

    scores = np.asarray(scores)
    if scores.ndim != 3 or scores.shape[-1] != len(ORIGINAL_SYMBOLS) or not np.isfinite(scores).all():
        raise ValueError("Expected finite CRNN scores with shape (batch, time, 38).")
    blank = len(ORIGINAL_SYMBOLS) - 1
    # 체크포인트의 디코딩 규칙을 따라 길이를 제한한 뒤 OOV를 제거합니다.
    def decode_row(row):
        run_starts = np.r_[True, row[1:] != row[:-1]] if row.size else np.empty(0, dtype=bool)
        indices = row[run_starts]
        decoded = indices[indices != blank][:ORIGINAL_MAX_LENGTH]
        return "".join(ORIGINAL_SYMBOLS[index] for index in decoded if index != 0)

    return [decode_row(row) for row in scores.argmax(axis=-1)]


def build_crnn():
    """4입력 CTC 학습 그래프와 영상만 받는 dense2 추론 모델을 구성합니다."""
    import tf_keras as keras

    layers = keras.layers
    width, height = ORIGINAL_SIZE
    image = keras.Input((height, width, 1), name="image", dtype="float32")
    labels = keras.Input((None,), name="label", dtype="float32")
    x = layers.Conv2D(32, 3, activation="relu", kernel_initializer="he_normal", padding="same", name="Conv1")(image)
    x = layers.MaxPooling2D(2, name="pool1")(x)
    x = layers.Conv2D(64, 3, activation="relu", kernel_initializer="he_normal", padding="same", name="Conv2")(x)
    x = layers.MaxPooling2D(2, name="pool2")(x)
    x = layers.Reshape((height // 4, (width // 4) * 64), name="reshape")(x)
    x = layers.Dense(64, activation="relu", name="dense1")(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, dropout=0.25))(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True, dropout=0.25))(x)
    probabilities = layers.Dense(len(ORIGINAL_SYMBOLS), activation="softmax", name="dense2")(x)
    input_length = keras.Input((1,), name="input_length", dtype="int64")
    label_length = keras.Input((1,), name="label_length", dtype="int64")

    def ctc_loss(inputs):
        scores, truth, timesteps, length = inputs
        return keras.backend.ctc_batch_cost(truth, scores, timesteps, length)

    loss = layers.Lambda(ctc_loss, output_shape=(1,), name="ctc")(
        [probabilities, labels, input_length, label_length],
    )
    full = keras.Model([image, labels, input_length, label_length], loss)
    return full, keras.Model(image, probabilities)


def load_original_weights(prefix, device="/CPU:0"):
    import tensorflow as tf

    if not Path(str(prefix) + ".index").is_file() and not prefix.is_file():
        raise FileNotFoundError(f"CRNN checkpoint prefix or weights file was not found: {prefix}")
    with tf.device(device):
        full, model = build_crnn()
        status = full.load_weights(str(prefix))
        if status is not None:
            status.assert_existing_objects_matched()

    def recognize(crop):
        with tf.device(device):
            return decode_original(model(crop, training=False).numpy())[0]

    return recognize


def read_settings(path):
    settings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("Recognizer configuration must be a JSON object.")
    if any(type(settings.get(k)) is not int or settings[k] < 1 for k in ("width", "height")):
        raise ValueError("Recognizer dimensions must be positive integers.")
    alphabet = settings.get("alphabet")
    if not isinstance(alphabet, str) or not alphabet or len(set(alphabet)) != len(alphabet):
        raise ValueError("Supply a nonempty alphabet of unique characters in training order.")
    blank = settings.get("blank_index")
    if type(blank) is not int or not 0 <= blank <= len(alphabet):
        raise ValueError("The CTC blank index is outside the supplied alphabet.")
    return settings


def select_score_output(outputs, settings):
    """SavedModel의 학습 손실과 문자별 점수를 출력 형태로 구분합니다."""
    expected_classes = len(settings["alphabet"]) + 1

    def compatible(shape):
        return shape.rank == 3 and shape[0] in (None, 1) and shape[-1] in (None, expected_classes)

    configured = settings.get("output_key")
    if configured is not None:
        if configured not in outputs:
            raise ValueError(f"SavedModel에 {configured!r} 출력이 없습니다.")
        shape = outputs[configured].shape
        if shape.rank is not None and not compatible(shape):
            raise ValueError(f"SavedModel 출력 {configured!r}은 (1, time, {expected_classes}) 문자 점수여야 합니다.")
        return configured

    candidates = [key for key, value in outputs.items() if compatible(value.shape)]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError("문자 점수 출력을 하나로 결정할 수 없습니다. output_key에 출력 키를 지정하세요.")


def load_recognizer(path, settings, device="/CPU:0"):
    import numpy as np
    import tensorflow as tf

    if not (path / "saved_model.pb").is_file():
        raise FileNotFoundError(f"SavedModel file missing in {path}")
    with tf.device(device):
        model = tf.saved_model.load(str(path))
    signature_name = settings.get("signature", "serving_default")
    if signature_name not in model.signatures:
        raise ValueError(f"SavedModel signature not found: {signature_name}")
    signature = model.signatures[signature_name]
    inputs = signature.structured_input_signature[1]
    image_key = settings.get("image_key", "image")
    label_key = settings.get("label_key", "label")
    if image_key not in inputs or set(inputs) - {image_key, label_key}:
        raise ValueError("SavedModel input signature does not match the configured image and label keys.")
    output_key = select_score_output(signature.structured_outputs, settings)
    max_length = settings.get("max_label_length")
    if label_key in inputs and (type(max_length) is not int or max_length < 1):
        raise ValueError("A positive max_label_length is required by this SavedModel.")

    def recognize(crop):
        kwargs = {image_key: tf.convert_to_tensor(crop, dtype=inputs[image_key].dtype)}
        if label_key in inputs:
            kwargs[label_key] = tf.zeros((1, max_length), dtype=inputs[label_key].dtype)
        with tf.device(device):
            scores = model.signatures[signature_name](**kwargs)[output_key].numpy()
        alphabet = settings["alphabet"]
        if scores.ndim != 3 or scores.shape[0] != 1 or scores.shape[2] != len(alphabet) + 1:
            raise ValueError("The output must contain per-character scores shaped (1, time, vocabulary + blank).")
        if not np.isfinite(scores).all():
            raise ValueError("SavedModel scores must be finite.")
        return ctc_decode(scores[0].argmax(axis=-1), alphabet, settings["blank_index"])

    return recognize
