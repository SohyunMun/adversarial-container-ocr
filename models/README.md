# 모델 입력과 파일 조건

이 저장소에는 논문 연구에 사용한 YOLOv4·CRNN 가중치, 클래스 파일, 학습 체크포인트 또는 SavedModel이 포함되어 있지 않습니다. 모델 파일을 받거나 호환성을 확인한 것으로 간주하지 않습니다. 사용자가 이용 권한과 출처를 확인한 파일을 로컬에 준비해야 합니다.

## YOLOv4 검출기

`recognize.py`는 OpenCV DNN으로 Darknet 형식의 YOLO 설정 `.cfg`, 가중치 `.weights`, 클래스 목록 `.names`를 읽습니다. 모델은 BIC와 TYPESIZE 검출 상자를 제공해야 합니다. 저장소에 있는 인터페이스 코드의 존재만으로 특정 외부 체크포인트의 클래스 순서, 입력 규격 또는 성능 호환성을 보장하지 않습니다.

## CRNN 인식기

CRNN은 회전·회색조·크기 조정된 ROI `(375, 75, 1)`을 입력받고 `(93, 38)` 시퀀스 점수를 출력하도록 정의되어 있습니다. 출력은 CTC 디코더와 38개 문자 클래스 설정을 따릅니다. 체크포인트는 `recognizer.py`가 제공하는 TensorFlow 가중치 prefix 또는 지원되는 SavedModel 형식이어야 합니다. 실제 연구 체크포인트가 없으므로 실제 가중치 호환성은 검증되지 않았습니다.

분석 Notebook과 단위 테스트는 초기화된 모델에 합성 입력을 전달해 형상·Forward Pass·저장·재로딩 동작을 확인합니다. 이는 실제 학습 가중치 또는 연구 모델의 호환성 검증과 다른 범위입니다.

## 로컬 실행 예

YOLO 설정·가중치·클래스 파일과 CRNN 가중치를 각각 준비한 뒤, 정답 Manifest와 함께 실행할 수 있습니다.

```bash
python recognize.py --manifest "local/evaluation.csv" --yolo-config "local/yolo.cfg" --yolo-weights "local/yolo.weights" --yolo-names "local/classes.names" --crnn-weights "local/crnn/variables/variables" --data-kind approved_local_data --device cpu
```

이미지 입력 규격, 모델 옵션과 평가 분모는 `python recognize.py --help` 및 [평가 방법](../docs/methodology.md)을 참고하세요. 입력 데이터·가중치·개별 예측·실행 로그에는 민감한 경로나 식별 정보가 포함될 수 있으므로 원격 공유를 피하고 접근 권한을 확인하세요.
