# 연구 결과와 검증 자료

이 디렉터리에는 공개 가능한 기존 연구 집계와 코드 검증용 합성 결과가 함께 있습니다. 수치를 해석할 때 자료의 출처와 평가 범위를 구분하세요. 논문 실험 전체를 재현하거나 연구 모델의 예측을 생성한 자료가 아닙니다.

## 논문 표 집계

`paper_results.csv`와 `figures/paper_comparison.svg`는 논문 표의 방법명과 수치를 보존합니다. 성공률, 보고 L2, 변경 픽셀 관련 보고값 및 시간은 CSV에 기록된 값 그대로입니다. 본문은 FGSM을 언급하지만 표 1은 PGD라고 표기하므로 현재 표의 이름을 임의로 고치지 않았습니다. L2 및 변경 픽셀 값의 단위나 정의를 확인하지 못했으므로 논문 보고값으로만 설명합니다.

![논문 표 1의 강건성 결과](figures/paper_comparison.svg)

## 별도 JSMA 시간 집계

`jsma_timing_summary.csv`는 Front_OK 표본 100장 중 성공 83장의 별도 실행 기록입니다. 전체 표본 평균은 260.83초, 성공 표본만 다시 계산한 평균은 284.82초입니다. 논문 표의 JSMA 100.83초와 표본·측정 조건이 같다는 근거가 없어 직접 비교하지 않습니다. 그래프 [`figures/robustness_results_ko.png`](figures/robustness_results_ko.png)는 이 두 CSV를 출처별로 읽어 표시하며 공격을 실행하지 않습니다.

## 합성 상자·문자열 코드 검증

`recognition_metrics.csv`, `ocr_report.json`, `figures/ocr_analysis.png`, `recognition_analysis.md`는 seed 43으로 만든 40개 합성 사례를 실제 Annotation 매칭·문자 편집 평가 코드에 입력한 결과입니다. 실제 컨테이너 이미지나 학습 모델 추론 결과가 아닙니다.

| 클래스 | TP / FP / FN | 중복 FP | 매칭 정답 CER | 전체 정답 CER | Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: |
| BIC | 33 / 7 / 7 | 7 | 19/182 = 10.44% | 54/217 = 24.88% | 35% |
| TYPESIZE | 26 / 5 / 14 | 5 | 14/101 = 13.86% | 70/157 = 44.59% | 30% |

전체 정답 CER에는 검출 누락을 빈 예측으로 포함합니다. matched-only CER는 IoU로 매칭된 정답만을 대상으로 합니다. 이 두 분모는 서로 다른 질문에 답합니다.

## 일반 영문 문자열 CPU Smoke Test

`synthetic_training_summary.json`, `synthetic_training_summary.csv`, `figures/synthetic_training.png`는 일반 영문 합성 문자열 24/8/8 분할에서 수행한 2 epoch CPU Smoke Test입니다. 학습·검증·테스트 코드 경로의 기본 동작 확인이며, 충분한 학습 규모의 비교 실험이나 컨테이너 OCR 연구 결과가 아닙니다. 입력 문자열과 가중치가 아닌 공개 요약만 추적합니다. 별도의 규모별 OCR 실험 자료는 이 저장소의 대표 강건성 연구 결과와 구분합니다.

## 평가 재생성

코드 검증용 합성 사례 요약과 그래프는 로컬에서 다음과 같이 만들 수 있습니다.

```bash
python analysis.py --seed 43 --output outputs/ocr_analysis --figure outputs/ocr_analysis.png
```

개별 입력·예측, 실행 로그와 체크포인트는 로컬에만 두세요. 공유 그래프를 다시 만들 때도 기존 CSV의 수치를 바꾸지 않습니다. 평가식과 제외 상태는 [`docs/methodology.md`](../docs/methodology.md), 평가 코드 실행 흐름은 [`docs/architecture.md`](../docs/architecture.md)를 참고하세요.
