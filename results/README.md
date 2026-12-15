# 평가와 연구 결과

이 디렉터리에는 공개 가능한 합성 평가 집계와 기존 논문 결과만 둡니다. 실제 이미지·문자열, 연구 가중치, 실행별 예측 로그는 `outputs/` 아래 로컬에 저장하며 원격에 추가하지 않습니다.

## 1. 데이터 검증과 분석

`prepare_dataset.py`는 사용자가 지정한 로컬 이미지·JSON 또는 Manifest에서 표본 수, 이미지 크기, 클래스별 유효 영역 수, 전사 길이, 누락·손상·중복 및 분할 중복을 계산합니다. 실행 보고서는 `outputs/dataset_validation/<실행 ID>/`에 기록됩니다.

현재 저장소에 AI Hub 원본 데이터가 없으므로 실제 데이터 분포 통계는 생성하지 않았습니다. 테스트에서 사용하는 합성 검증 표본은 입력 처리 회귀 검사이며 AI Hub 통계로 해석하지 않습니다. 입력 조건은 [데이터 안내](../data/README.md)를 참조하세요.

## 2. 객체 검출 평가

JSON 라벨과 동일 클래스의 검출 박스를 IoU 기준으로 일대일 매칭합니다. [공유 합성 집계](recognition_metrics.csv)의 40개 가상 이미지에서 BIC는 33 TP·7 FP·7 FN, Precision·Recall·F1은 각각 0.825였습니다. TYPESIZE는 26 TP·5 FP·14 FN이며 Precision 0.839, Recall 0.650, F1 0.732였습니다. 검출은 IoU 0.5 조건입니다. 이 결과는 모델 출력이 아니라 생성한 박스 사례입니다.

## 3. 문자 인식 평가

`Exact Match Rate`는 정규화 문자열의 완전 일치 비율입니다. `CER`는 전체 편집 오류 수를 참조 문자 수로 나눈 micro 비율입니다. 삽입·삭제·치환 합계, 참조 문자 수, 평가 표본 수를 함께 저장합니다. 표본 또는 정답 문자가 없으면 성능값은 `null`입니다.

## 4. 단계별 오류 분석

![합성 박스와 문자열의 클래스별 검출, CER, 편집 오류](figures/ocr_analysis.png)

| 클래스 | TP / FP / FN | 매칭 정답 CER | 전체 정답 CER | 전체 Exact Match |
| --- | ---: | ---: | ---: | ---: |
| BIC | 33 / 7 / 7 | 10.44% (33개) | 24.88% (40개) | 35.00% |
| TYPESIZE | 26 / 5 / 14 | 13.86% (26개) | 44.59% (40개) | 30.00% |

미검출 정답은 전체 정답 CER에서 빈 문자열 예측과 삭제 오류로 반영됩니다. 추가 검출은 FP·중복 검출로 별도 집계되어 OCR CER에 합산되지 않습니다. 정답 길이별 표와 삽입·삭제·치환 수는 [상세 합성 분석](recognition_analysis.md)과 `ocr_report.json`에 있습니다.

## 5. 일반 합성 문자 영상 학습

24개 Train, 8개 Validation, 8개 Test 일반 영문 단어를 서로 겹치지 않게 구성했습니다. 기존 CRNN의 학습 그래프로 2 epoch를 CPU에서 실행하고, 검증 CER가 낮은 체크포인트를 다시 로드한 뒤 Test를 한 번 평가했습니다. 파라미터 수는 459,494개, 학습 시간은 7.49초였습니다.

![일반 영문 단어 학습·검증 손실과 CER](figures/synthetic_training.png)

최종 Test CER는 0.8333 (40/48 문자 오류), Exact Match Rate 0/8입니다. Validation CER가 첫 epoch 1.0909, 둘째 epoch 0.8636이었습니다. 짧은 예제의 결과는 낮은 인식률을 그대로 기록했으며 실제 컨테이너 데이터나 연구 CRNN의 성능을 뜻하지 않습니다. 상세 비민감 집계는 `synthetic_training_summary.json`과 `.csv`에 있습니다. 체크포인트와 표본 이미지 자체는 로컬 `outputs/synthetic_training/`에만 저장합니다.

이 실험은 실제 CRNN 구조의 학습·Validation 기반 선택·체크포인트 저장과 재로딩·CTC 디코딩·분리 Test 평가 흐름을 실행합니다. 별도 단위 테스트의 SavedModel은 검증용 작은 TensorFlow fixture입니다. 실제 YOLOv4 또는 기존 연구 가중치의 추론은 수행하지 않았습니다.

## 6. GPU 학습 규모 비교

`experiments/scale_training.py`는 일반 합성 영문 문자열로 Train 500·1,500·5,000개, 공통 Validation·Test 각 1,000개를 구성합니다. Train 집합은 규모 순서로 중첩되고 평가 집합은 공유됩니다. 각 실행은 최대 20 epoch, Validation CER 기반 선택, patience 5를 사용하며 선택된 체크포인트를 별도 프로세스에서 다시 평가합니다. 이 실험은 기존 CPU Smoke Test와 별개이며 컨테이너 OCR 성능을 뜻하지 않습니다.

세 규모가 같은 seed·분할 manifest·평가 조건으로 모두 완료된 경우에만 다음 비민감 집계와 그래프를 생성합니다. 가중치와 개별 예측은 `outputs/`에만 저장합니다.

- `gpu_scale_summary.csv`, `gpu_scale_summary.json`: 규모별 Validation/Test CER, Exact Match, 편집 오류 수, epoch·step·시간과 설정 그룹.
- `gpu_scale_history.csv`: epoch별 학습·검증 loss 및 Validation CER.
- `gpu_scale_by_length.csv`: 참조 문자열 길이별 CER, Exact Match 및 삽입·삭제·치환 수.
- `figures/gpu_scale_training.png`, `figures/gpu_scale_losses.png`: 규모별 집계와 loss 그래프.

GPU 학습 규모 비교 결과는 아직 생성되지 않았습니다. 실제 세 실행이 완료되기 전에는 성능 수치를 보고하지 않습니다.

## 7. 기존 강건성 연구 결과

![기존 논문 표와 별도 JSMA 시간 집계](figures/robustness_results_ko.png)

기존 논문 표 CSV에 기록된 공격 성공률은 PGD 95%, JSMA 83%, Square 52%, ZOO 35%입니다. 관련 [기존 비교 SVG](figures/paper_comparison.svg)와 수치 파일은 변경하지 않았습니다.

논문 본문에는 FGSM, 표 1에는 PGD가 적혀 있어 표의 명칭에 따라 결과를 관리합니다. 같은 실행으로 단정하지 않으며, L2 값과 변경 픽셀 수의 구현상 단위를 논문 보고값과 동일하다고 가정하지 않습니다. 이 저장소는 새 공격 생성이나 공격 최적화를 수행하지 않습니다.

## 8. JSMA 실행 시간 집계

| 집계 범위 | 표본 | 평균 시간 |
| --- | ---: | ---: |
| 논문 표 | 해당 연구 표의 보고 조건 | 100.83초 |
| 별도 실행 전체 | 100장 | 260.83초 |
| 별도 실행 성공 표본만 재계산 | 83장 | 284.82초 |

별도 CSV의 전체 실행 시간은 26,083.27초입니다. 논문 결과와 별도 측정의 환경·표본 일치가 확인되지 않아 직접 비교로 해석하지 않습니다. 숫자의 출처는 [논문 표 CSV](paper_results.csv)와 [별도 시간 CSV](jsma_timing_summary.csv)입니다.

## 9. 파일과 Notebook

- `recognition_metrics.csv`, `ocr_report.json`: 기존 합성 박스·문자열 평가 집계. 원본 수치를 보존합니다.
- `synthetic_training_summary.json`, `synthetic_training_summary.csv`: 이번 일반 OCR 학습의 비민감 집계.
- `figures/ocr_analysis.png`: 기존 합성 집계에서 다시 만든 한국어 그래프.
- `figures/synthetic_training.png`: 실제 수행한 합성 학습 이력.
- `figures/robustness_results_ko.png`: 논문 CSV와 별도 시간 CSV를 구분해 표시.
- `figures/paper_comparison.svg`: 기존 학술 연구 그래프.
- `notebooks/01_data_analysis.ipynb`–`04_robustness_analysis.ipynb`: 검증, 모델 실행, 오류 분석, 기존 연구 결과 Notebook.

정의와 분모 조건은 [평가 방법](../docs/methodology.md)에 정리했습니다.
