# 원본 코드와 OCR 평가

| 확인한 로컬 원본 | 확인 사항 |
| --- | --- |
| `bic_utils.py` | YOLO 로더, JSON 상대 경로 매핑, IoU와 CRNN 구조, 문자 테이블·CTC 디코딩 |
| `main.py`, `main.ipynb` | 네 입력의 CTC 학습 그래프에 `variables/variables` 복원, `dense2` 인식 그래프 사용, Front/Door의 BIC·TYPESIZE 평가 |
| `yolo_crnn.py` | Keras 로더와 SavedModel 시그니처 경로, 문자 예측 출력 선택 |
| `select_ok_images.py` | 75×375 입력 전처리 및 BIC 문자열 형식 검사를 이용한 선별 |
| `pgd_attack.py`, `pgd_attack art.py` | 각각 로컬 구현과 ART 기반의 별도 실험 러너. 논문의 PGD 행에 대응하는 실행 기록은 확인되지 않음 |

기존 저장소의 SavedModel 전용 어댑터에 원본 가중치 경로를 추가했습니다. 원본 네트워크는 Conv2D 32/64, Dense 64, BiLSTM 128/64, Dense 38 softmax입니다. 375 높이에서 두 번 풀링하므로 인식 결과는 `(batch, 93, 38)`입니다. `ctc`의 결과는 학습 손실이고, 원본 인식은 `dense2` 확률을 읽습니다. 토큰 0은 OOV, 마지막 37은 원본 CTC blank입니다. greedy 디코딩은 argmax를 써서 softmax를 반복하지 않습니다.

## 평가 변경점

기존 연구의 루프는 각 예측에 가장 높은 IoU의 라벨을 개별 매칭했습니다. 동일 라벨이 여러 번 사용될 수 있었고, 탐지가 없는 이미지는 건너뛰었습니다. 현재 JSON 모드는 클래스별 NMS를 적용한 뒤 IoU가 높은 순서로 일대일 매칭합니다. IoU는 볼록 사각형의 교집합/합집합이며 임계값 비교 전에 반올림하지 않습니다.

| 지표 | 정의 |
| --- | --- |
| 검출 TP/FP/FN | IoU 임계값 내 일대일 매칭, 미매칭 탐지, 미매칭 정답 |
| 검출 Precision·Recall·F1 | 위 카운트에서 계산. 평균 IoU는 매칭 영역 기준 |
| OCR Exact Match / CER | 공백·대소문자를 정규화한 정답 일치와 전체 참조 문자 수당 편집 거리. 미검출은 빈 예측 |
| ISO Syntax Rate | BIC의 문자·숫자 배치 및 분류 문자 형식. 체크 디지트 검증은 별개의 판정 |

논문 결과와 보관 로그는 그대로 유지했습니다. 기존 `RecogResult`의 누적 카운트는 수정된 검출 지표로 변환하거나 논문 정확도와 합산할 근거가 없습니다. [결과 출처](../results/README.md)
