# YOLOv4와 CRNN 실행

이용 권한이 있는 YOLOv4 설정(`.cfg`), 가중치(`.weights`), 클래스 목록(`.names`)을 준비합니다. 클래스 순서를 검출 모델과 맞추고 BIC를 포함합니다.

```bash
python recognize.py --manifest data/test.csv --yolo-config models/detector.cfg --yolo-weights models/detector.weights --yolo-names models/detector.names --legacy-weights models/crnn/variables/variables
```

`--legacy-weights`는 TensorFlow 체크포인트의 접두어 또는 지원하는 가중치 파일을 받습니다. 4입력 CRNN에 가중치를 읽고, 영상만 받아 문자 확률을 반환하는 `dense2`를 추론에 사용합니다. 입력은 폭 75, 높이 375의 회색조 영상입니다. 문자 사전은 OOV, 숫자, 대문자, blank 순서이며 blank 인덱스는 37입니다.

SavedModel은 `--saved-model 모델디렉터리 --recognizer-config 설정.json`으로 지정합니다. 설정에 `width`, `height`, `alphabet`(blank 제외), `blank_index`가 필요합니다. 선택 키는 `signature`, `image_key`, `label_key`, `output_key`이며 라벨 입력이 있는 모델은 `max_label_length`가 필요합니다. 문자 출력은 `(1, time, len(alphabet)+1)` 형태입니다. 자동 선택이 모호하면 `output_key`에 문자 점수의 키를 지정합니다.

YOLOv4는 CPU에서 실행합니다. CRNN도 기본 CPU이며 TensorFlow에서 GPU를 사용할 수 있으면 `--device gpu`를 지정합니다. 체크포인트와 SavedModel 로딩은 합성 모델로 검증했습니다.
