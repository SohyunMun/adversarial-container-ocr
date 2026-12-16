# 평가 방법과 범위

이 문서는 저장소의 현재 코드가 계산하는 지표와 기존 논문 집계의 해석 범위를 설명합니다. 코드 기능 확인과 연구 실험 재현은 구분합니다. 실제 데이터·연구 모델 가중치가 저장소에 없어 논문 실험을 이 저장소만으로 재현할 수 없습니다.

## OCR 파이프라인

OpenCV DNN으로 사용자가 준비한 Darknet YOLOv4 설정과 가중치를 읽습니다. 검출된 컨테이너 코드 영역은 회전·회색조·크기 조정 후 CRNN에 입력됩니다. CRNN의 시퀀스 출력은 CTC 디코더로 문자열로 변환됩니다. 저장소의 기본 입력 형상, 문자 사전과 체크포인트 인터페이스는 [`models/README.md`](../models/README.md)에 설명되어 있습니다.

실제 연구 가중치가 없으므로 체크포인트 로딩 및 출력 호환성을 검증하지 않았습니다. 합성 입력에 대한 모델 인터페이스 테스트가 실행되더라도 이는 실제 연구 모델의 검증이나 논문 결과의 재현을 뜻하지 않습니다.

## Detection 평가

JSON의 BIC·TYPESIZE Annotation과 검출 상자를 IoU 기준으로 매칭합니다. 매칭된 상자는 TP, 매칭되지 않은 검출은 FP, 매칭되지 않은 정답은 FN입니다. 중복 검출은 추가 FP로 셉니다. Precision·Recall·F1은 이 매칭에서 계산하며, 설정된 IoU 임계값에 따른 단일 평가입니다. AP·mAP라고 해석하지 않습니다.

## 문자열 인식 평가

문자열을 대문자로 정규화한 뒤 Exact Match Rate, micro CER, 삽입·삭제·치환 수를 계산합니다.

- **Matched-only OCR**: IoU 매칭된 정답만 포함합니다. 인식 결과가 없는 항목도 빈 문자열 예측으로 포함합니다.
- **전체 정답 기준 OCR**: Annotation이 유효한 평가 표본의 모든 정답 문자열을 포함합니다. 검출 누락과 검출기 오류는 빈 예측으로 계산되어 삭제 오류와 CER에 반영됩니다.
- **Manifest OCR**: `image,reference`로 예측 문자열을 평가합니다. 검출 위치 정답은 없으므로 Detection 지표를 계산하지 않습니다.

인식기 입력 실패는 빈 문자열 예측으로 기록합니다. 인식 가능 표본에 한정한 조건부 OCR 통계도 별도로 제공될 수 있으므로 전체 정답 분모의 통계와 혼동하지 않습니다.

`evaluation.py`의 `iso_syntax_rate`는 예측 문자열이 `[A-Z]{3}[UJZ][0-9]{7}` 정규식에 맞는 비율입니다. 이는 기본 문자열 형식 검사이며 정답 문자열과의 정확 일치율은 Exact Match로 별도 계산합니다. 정규식은 ISO 6346 체크 디지트를 검증하거나 전체 표준 적합성을 판정하지 않습니다. 따라서 높은 `iso_syntax_rate`만으로 인식 정확도나 식별자의 유효성을 의미하지 않습니다.

## Manifest 중복 검사의 범위

`prepare_dataset.py`는 Manifest의 이미지 경로를 절대 경로로 정규화하고 대소문자를 구분하지 않는 key로 같은 경로의 중복 행과 서로 다른 분할에 반복된 경로를 찾습니다. 정답 문자열 중복 및 이미지 콘텐츠 해시는 비교하지 않으며, 파일명이 다른 동일 영상도 검출하지 못할 수 있습니다. 이 검사는 실제 연구 표본의 촬영 단위 또는 표본 독립성을 입증하지 않습니다. 합성 OCR 규모 실험에 있던 문자열·이미지 해시 검증은 별도 코드 경로이며 일반 Manifest 검사에 포함되지 않습니다.

## 처리 상태와 평가 분모

`annotations.py`의 JSON Annotation 평가에서 `evaluation_scope.model_metric_image_denominator`는 이미지 디코딩과 Annotation 검증을 통과한 표본 수입니다. 다음 상태는 서로 다른 의미이며 JSON 보고서와 `processing_summary.csv`의 상태 집계에 기록됩니다.

| 상태 | 처리 | 모델 지표 분모 |
| --- | --- | --- |
| `completed` | 이미지·Annotation 처리를 마침 | 포함 |
| `detection_failed` | 검출기가 정상 반환했지만 정답 상자와 매칭되지 않음 | 포함, 해당 정답은 FN 및 빈 OCR 예측 |
| `partial_detection` | 일부 정답만 검출 | 포함, 누락 정답은 FN 및 빈 OCR 예측 |
| `detection_error` | 검출 호출이 예외로 실패 | 포함, 검출 없음으로 집계해 정답을 FN 및 빈 OCR 예측으로 처리하고 시스템 실패도 기록 |
| `recognition_error` | 매칭된 영역의 인식 호출이 예외로 실패 | 포함, 빈 문자열 예측과 시스템 실패로 기록 |
| `image_error` | 이미지 디코딩 실패 | 제외, 실패 수와 전체 평가 분모를 별도 기록 |
| `invalid_annotation` | JSON·Polygon·라벨 검증 실패 | 제외, 잘못된 Annotation 수를 별도 기록 |
| `evaluation_unavailable` | 입력 파일이 없거나 평가 쌍을 구성할 수 없음 | 제외, 평가 불가 수를 별도 기록 |

따라서 모델 지표의 분모는 저장된 이미지 전체 수와 같지 않을 수 있습니다. 이미지 처리 실패를 정상 빈 OCR 출력으로 취급하지 않습니다. 반면 모델이 이미지를 받았으나 검출을 놓친 경우는 시스템이 평가 가능한 입력에서 놓친 결과이므로 FN과 빈 예측으로 반영합니다. 보고서의 `images_seen`, `images_in_model_metrics`, `images_unscored`, `image_processing_failure_samples`, `invalid_annotation_samples`, `evaluation_unavailable_samples`를 함께 확인해야 합니다.

`recognize.py`의 Manifest 평가도 처리에 성공한 입력 쌍만 OCR 지표 분모에 포함하며, 이미지 처리 실패는 제외 수로 명시합니다. 검출기 오류·검출 누락·인식 오류는 코드가 집계하는 빈 예측 규칙을 따릅니다. `--images` 추론 전용은 정답이 없어 성능 지표를 계산하지 않습니다.

## 논문 집계의 해석

`results/paper_results.csv`는 논문 표에 보고된 성공률, L2, 변경 픽셀 관련 값과 시간을 보존합니다. 논문 본문은 FGSM, 표 1은 PGD라고 적혀 있어 그 차이를 임의로 통일하지 않습니다. L2 및 변경 픽셀 관련 값의 단위·계산 정의는 원자료에서 확인되지 않아 보고값으로만 다룹니다.

`results/jsma_timing_summary.csv`는 별도 Front_OK 100장 실행의 집계입니다. 논문 표의 JSMA 시간과 실험 표본·측정 조건이 같다고 확인되지 않았으므로 두 시간은 직접 비교하지 않습니다. 이 저장소의 결과 그래프는 이 기존 집계 파일만 읽으며 새 공격을 실행하지 않습니다. [결과 파일 안내](../results/README.md)
