# 모델 준비와 인식 실행

허가된 로컬 YOLOv4 `.cfg`, `.weights`, `.names`와 CRNN 체크포인트를 준비합니다. 팀 보관본에서 YOLO 파일 기본 이름은 `yolov4_nia_od`입니다.

```text
python recognize.py --manifest data/test.csv --yolo-config models/detector.cfg --yolo-weights models/detector.weights --yolo-names models/detector.names --legacy-weights models/crnn/variables/variables
```

`--legacy-weights`에는 TensorFlow 체크포인트의 접두어를 지정합니다. 원본과 같은 4입력 학습 구조를 구성해 가중치를 읽고 image-only `dense2` 모델을 사용합니다. CPU 기본이며 GPU가 설치된 TensorFlow 환경에서는 `--device gpu`를 지정할 수 있습니다. YOLO OpenCV DNN은 CPU에서 실행합니다.

기존 `--saved-model 모델디렉터리 --recognizer-config 설정.json` 경로도 사용할 수 있습니다. 설정은 `width`, `height`, `alphabet`(blank 제외), `blank_index`를 요구합니다. 선택 키는 `signature`, `image_key`, `label_key`, `output_key`이며 라벨 입력이 있는 경우 `max_label_length`가 필요합니다. 선택한 출력은 배치 1의 rank-3 문자 점수여야 합니다. 현재 가중치는 별도 제공되지 않습니다.
