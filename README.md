# 컨테이너 OCR 강건성 평가 | Container OCR Robustness

2025년 스마트해운물류 × ICT 멘토링 공동 연구. YOLOv4로 코드 영역을 찾고 CRNN으로 읽는 과정에서 입력 교란이 인식에 미치는 영향을 평가했습니다.

## 연구 논문

**적대적 AI 공격 기반 ISO 컨테이너 코드 인식 보안성 강화 솔루션의 구현**

**Implementation of a Security-Enchancement Solution for ISO 6346 Container Code Recognition against Adversarial AI Attacks**

영문 제목은 제출 PDF 표기를 따릅니다. 논문집에서는 *Security-Enhancement*로 표기합니다.

Seon-Ah Kim, Mi-Ji Kim, So-Hyun Mun, Jae-Yeon Jeong, and Hyun-Joo An. *2025 Annual Conference of KIPS (ACK 2025)*, 32(2), pp. 872–873, 2025년 11월. [학술대회 논문집](https://kiss.kstudy.com/Detail/Ar?key=4210054) · [학술대회 프로그램](https://di0zxmb8pwajl.cloudfront.net/kips/conference/ack2025/ACK_programbook_2025.pdf#page=36).

## 인식 파이프라인과 데이터

- **데이터** — 동양시스템즈 주관 [AI Hub 커넥티드 항만을 위한 물류 인프라 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523). 논문은 크레인에서 전면을 촬영한 컨테이너 이미지 31,161장과 무작위 테스트 100장을 보고합니다.
- **검출** — OpenCV DNN으로 YOLOv4를 실행합니다. 원본 608×608 설정과 ROI 전처리에 맞춰 영역을 회전하고 75×375 그레이스케일 영상으로 변환합니다.
- **인식** — 두 CNN 블록과 두 Bidirectional LSTM을 거친 문자 확률을 CTC로 디코딩합니다. 원본 체크포인트 경로에서 `dense2`를 인식 출력으로 사용합니다. [데이터 안내](data/README.md) · [모델 입출력과 실행 예시](models/README.md)

## 논문 실험 결과

표 1의 수치를 그대로 옮겼습니다. 실험 설정에는 **FGSM**, 결과 표에는 **PGD**로 기재되어 있습니다.

| 논문 표의 기법 | 성공률 | 보고된 L2 | 평균 변경 픽셀 | 평균 시간(초) |
| --- | ---: | ---: | ---: | ---: |
| PGD | 95.00% | 326.64 | 858.88 | 5.45 |
| JSMA | 83.00% | 267.98 | 110.35 | 100.83 |
| Square | 52.00% | 401.00 | 798.38 | 45.34 |
| ZOO | 35.00% | 2,350.00 | 498,450.54 | 7,223.45 |

![논문 표 1의 성공률 비교](results/figures/paper_comparison.svg)

표에서 PGD로 표시된 행의 성공률이 가장 높았고, JSMA의 변경 픽셀 수가 가장 적었습니다. JSMA 보관 로그의 평균은 전체 **260.83초**, 성공 샘플 **284.82초**입니다. 성공 샘플만 집계해도 논문에 보고된 **100.83초**와의 차이를 설명할 수 없습니다. [결과 출처와 집계 조건](results/README.md)

## 코드 구성과 사용법

| 경로 | 역할 |
| --- | --- |
| `recognize.py`, `recognizer.py` | YOLOv4 검출·전처리, 원본 CRNN 체크포인트 및 SavedModel 인식 |
| `annotations.py`, `evaluation.py` | AI Hub JSON 경로 매칭, IoU 검출 지표, 정답 기반 OCR 평가 |
| `tests/`, `results/`, `docs/` | 합성 검증, 논문 및 보관 결과, 원본 코드 비교 |

```text
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python evaluation.py data/clean_predictions.csv
python recognize.py --help
```

Manifest는 이미지별 BIC 인식 평가에 사용합니다. JSON 모드는 BIC와 TYPESIZE를 클래스별로 일대일 매칭하고, 미검출도 OCR 평가에 포함합니다. ISO 형식 통과율과 정답 일치율은 별도 지표입니다. [검출 및 OCR 지표 정의](docs/methodology.md)

## 구현 범위

원본 모델 구조와 문자 사전, 회전·정규화, JSON 경로 대응을 반영했습니다. 중복 검출과 검출 누락의 집계 방식은 보완했습니다. 합성 입력과 체크포인트를 사용해 검증했으며 실제 가중치 호환성, 논문 실험 재실행, 항만 운영 환경의 성능은 확인하지 않았습니다. 이미지·식별값·가중치는 Git에 포함하지 않습니다.
