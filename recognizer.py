"""CRNN 설정, 체크포인트 로딩 및 CTC 디코딩을 관리합니다."""

import json
from pathlib import Path

CRNN_SYMBOLS = ("[UNK]", *"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", "_")
CRNN_INPUT_SIZE = (75, 375)  # width, height
CRNN_MAX_LENGTH = 11

# 기존 사용자 코드와 연구 체크포인트의 호환 별칭입니다.
ORIGINAL_SYMBOLS = CRNN_SYMBOLS
ORIGINAL_SIZE = CRNN_INPUT_SIZE
ORIGINAL_MAX_LENGTH = CRNN_MAX_LENGTH


def ctc_minimum_timesteps(text):
    """CTC collapse를 위해 필요한 최소 시점 수를 계산합니다."""
    if not isinstance(text, str) or not text:
        raise ValueError("CTC 정답 문자열은 비어 있지 않은 문자열이어야 합니다.")
    return len(text) + sum(text[index] == text[index - 1] for index in range(1, len(text)))


def ctc_decode(indices, alphabet, blank_index, oov_index=None):
    labels = list(alphabet) if not isinstance(alphabet, str) else list(alphabet)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("The CTC alphabet must contain unique symbols.")
    if type(blank_index) is not int or not 0 <= blank_index <= len(labels):
        raise ValueError("The CTC blank index is outside the output alphabet.")
    if oov_index is not None and (type(oov_index) is not int or not 0 <= oov_index < len(labels)):
        raise ValueError("The OOV index is outside the output alphabet.")
    prior = None
    result = []
    for index in indices:
        if type(index) not in (int,) and not getattr(index, "__index__", None):
            raise ValueError("CTC class indices must be integers.")
        index = int(index)
        if not 0 <= index <= len(labels):
            raise ValueError("Class index is outside the supplied CTC alphabet.")
        if index != prior and index != blank_index:
            label_index = index if index < blank_index else index - 1
            if label_index != oov_index:
                result.append(labels[label_index])
        prior = index
    return "".join(result)


def decode_crnn_scores(scores, symbols=CRNN_SYMBOLS, max_label_length=CRNN_MAX_LENGTH,
                       blank_index=None, oov_index=0):
    import numpy as np

    symbols = tuple(symbols)
    if blank_index is None:
        blank_index = len(symbols) - 1
        labels = symbols[:-1]
    elif blank_index == len(symbols):
        labels = symbols
    else:
        labels = symbols[:blank_index] + symbols[blank_index + 1:]
    scores = np.asarray(scores)
    if scores.ndim != 3 or scores.shape[-1] != len(labels) + 1 or not np.isfinite(scores).all():
        raise ValueError(f"Expected finite CRNN scores with shape (batch, time, {len(labels) + 1}).")
    if type(max_label_length) is not int or max_label_length < 1:
        raise ValueError("Maximum label length must be a positive integer.")
    decoded = []
    for row in scores.argmax(axis=-1):
        text = ctc_decode(row, labels, blank_index, oov_index=oov_index)
        decoded.append(text[:max_label_length])
    return decoded


def decode_original(scores):
    """기존 연구 문자 사전과 빈번히 사용된 디코더 호출을 유지합니다."""
    import numpy as np

    scores = np.asarray(scores)
    if scores.ndim != 3 or scores.shape[-1] != len(CRNN_SYMBOLS) or not np.isfinite(scores).all():
        raise ValueError("Expected finite CRNN scores with shape (batch, time, 38).")
    output = []
    for row in scores.argmax(axis=-1):
        output.append(ctc_decode(row, CRNN_SYMBOLS[:-1], len(CRNN_SYMBOLS) - 1,
                                 oov_index=0)[:CRNN_MAX_LENGTH])
    return output


def build_crnn():
    """4입력 CTC 학습 그래프와 영상만 받는 dense2 추론 모델을 구성합니다."""
    import tf_keras as keras

    layers = keras.layers
    width, height = CRNN_INPUT_SIZE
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
    probabilities = layers.Dense(len(CRNN_SYMBOLS), activation="softmax", name="dense2")(x)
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


def load_crnn_weights(prefix, device="/CPU:0"):
    import tensorflow as tf

    prefix = Path(prefix)
    if not Path(str(prefix) + ".index").is_file() and not prefix.is_file():
        raise FileNotFoundError(f"CRNN checkpoint prefix or weights file was not found: {prefix}")
    with tf.device(device):
        full, model = build_crnn()
        status = full.load_weights(str(prefix))
        if status is not None and hasattr(status, "assert_existing_objects_matched"):
            status.assert_existing_objects_matched()
    if tuple(model.input_shape[1:]) != (CRNN_INPUT_SIZE[1], CRNN_INPUT_SIZE[0], 1) or \
       model.output_shape[-1] != len(CRNN_SYMBOLS):
        raise ValueError("Loaded CRNN model shape does not match the configured research topology.")

    def recognize(crop):
        with tf.device(device):
            return decode_crnn_scores(model(crop, training=False).numpy())[0]

    return recognize


# 기존 코드가 사용하던 이름을 하위 호환용으로 유지합니다.
load_original_weights = load_crnn_weights


def read_settings(path):
    settings = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("Recognizer configuration must be a JSON object.")
    if any(type(settings.get(k)) is not int or settings[k] < 1 for k in ("width", "height")):
        raise ValueError("Recognizer dimensions must be positive integers.")
    alphabet = settings.get("alphabet")
    if isinstance(alphabet, str):
        alphabet = list(alphabet)
    if not isinstance(alphabet, list) or not alphabet or any(not isinstance(s, str) or len(s) != 1 for s in alphabet):
        raise ValueError("alphabet must be a nonempty string or a list of single-character labels.")
    if len(set(alphabet)) != len(alphabet):
        raise ValueError("alphabet labels must be unique.")
    settings["alphabet"] = alphabet
    blank = settings.get("blank_index")
    if type(blank) is not int or not 0 <= blank <= len(alphabet):
        raise ValueError("The CTC blank index is outside the supplied alphabet.")
    oov = settings.get("oov_index")
    if oov is not None and (type(oov) is not int or not 0 <= oov < len(alphabet)):
        raise ValueError("The OOV index is outside the supplied alphabet.")
    if settings.get("score_type", "probabilities") not in ("probabilities", "logits"):
        raise ValueError("score_type must be 'probabilities' or 'logits'.")
    return settings


def select_score_output(outputs, settings):
    """SavedModel 학습 손실과 문자별 점수 Tensor를 구분합니다."""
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

    path = Path(path)
    if not (path / "saved_model.pb").is_file():
        raise FileNotFoundError(f"SavedModel file missing in {path}")
    settings = dict(settings)
    settings["alphabet"] = list(settings["alphabet"]) if isinstance(settings["alphabet"], str) else settings["alphabet"]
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
    image_shape = inputs[image_key].shape
    if image_shape.rank != 4 or image_shape[-1] not in (1, None) or image_shape[0] not in (1, None):
        raise ValueError("SavedModel image input must have shape (1, height, width, 1).")
    settings.setdefault("height", int(image_shape[1]) if image_shape[1] is not None else None)
    settings.setdefault("width", int(image_shape[2]) if image_shape[2] is not None else None)
    if any(type(settings.get(key)) is not int or settings[key] < 1 for key in ("width", "height")):
        raise ValueError("Recognizer dimensions must be configured when the SavedModel shape is dynamic.")
    alphabet = settings.get("alphabet")
    if isinstance(alphabet, str):
        alphabet = list(alphabet)
        settings["alphabet"] = alphabet
    if not isinstance(alphabet, list) or not alphabet or any(not isinstance(symbol, str) or len(symbol) != 1 for symbol in alphabet):
        raise ValueError("SavedModel alphabet must contain single-character labels.")
    if len(set(alphabet)) != len(alphabet):
        raise ValueError("SavedModel alphabet labels must be unique.")
    blank_index = settings.get("blank_index")
    if type(blank_index) is not int or not 0 <= blank_index <= len(alphabet):
        raise ValueError("The CTC blank index is outside the supplied alphabet.")
    oov_index = settings.get("oov_index")
    if oov_index is not None and (type(oov_index) is not int or not 0 <= oov_index < len(alphabet)):
        raise ValueError("The OOV index is outside the supplied alphabet.")
    if settings.get("score_type", "probabilities") not in ("probabilities", "logits"):
        raise ValueError("score_type must be 'probabilities' or 'logits'.")
    output_key = select_score_output(signature.structured_outputs, settings)
    max_length = settings.get("max_label_length")
    if label_key in inputs and (type(max_length) is not int or max_length < 1):
        raise ValueError("A positive max_label_length is required by this SavedModel.")
    if settings["height"] != image_shape[1] or settings["width"] != image_shape[2]:
        raise ValueError("Configured image dimensions do not match the SavedModel signature.")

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
        indices = scores[0].argmax(axis=-1)
        return ctc_decode(indices, alphabet, settings["blank_index"], settings.get("oov_index"))

    return recognize
