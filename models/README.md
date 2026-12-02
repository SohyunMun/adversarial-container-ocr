# OCR models

Use authorized local copies of the Darknet YOLOv4 configuration, weights, and class names plus the TensorFlow CRNN SavedModel directory. The archive inventory shows `yolov4_nia_od.cfg`, `yolov4_nia_od.weights` and `yolov4_nia_od.names`. The detector model's redistribution terms and a public CRNN weight release could not be verified. The recognizer model is used through its SavedModel signature and does not require Keras architecture reconstruction.

```text
python recognize.py --manifest data/test.csv --yolo-config models/detector.cfg --yolo-weights models/detector.weights --yolo-names models/detector.names --saved-model models/recognizer --recognizer-config models/recognizer.json
```

The recognition configuration is a local JSON file with positive integer `width` and `height`, a string `alphabet` in training order excluding CTC blank, and the integer `blank_index` in the full output classes. Optional signature keys are `signature` (default `serving_default`), `image_key` (`image`), `label_key` (`label`), and `output_key` (`ctc_loss`). If the signature requires a label input, supply `max_label_length` in the configuration for the placeholder. This adapter runs recognition on CPU. Confirm the dimensions, symbol order, placeholder length, and output type against the approved model before use.
