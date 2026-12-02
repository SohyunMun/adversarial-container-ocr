# 컨테이너 OCR 강건성 평가 | Container OCR Robustness

**2025년 스마트해운물류 × ICT 멘토링 공동 연구** · **한국정보처리학회 ACK 2025** · YOLOv4, OpenCV DNN, TensorFlow, CRNN

항만에서 촬영한 컨테이너 이미지의 입력 교란이 ISO 6346 코드 인식 성능에 미치는 영향을 분석했습니다. [학술대회 논문](https://kiss.kstudy.com/Detail/Ar?key=4210054)

## 핵심 연구 내용

- YOLOv4와 CRNN을 결합한 컨테이너 코드 검출 및 문자 인식 파이프라인 구축
- 적대적 공격 기법별 인식 실패율, 교란 크기, 변경 픽셀 수 및 실행 시간 비교
- 공격 효과와 이미지 변화량 사이의 trade-off 분석을 통한 OCR 모델의 취약점 평가

## 연구 설정

**Dataset:** [AI Hub 커넥티드 항만을 위한 물류 인프라 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523)

크레인에서 촬영한 컨테이너 전면 이미지 31,161장을 대상으로 연구를 진행했으며, 기법별 비교 실험에는 무작위로 선택한 테스트 이미지 100장을 사용했습니다.

**Model:** YOLOv4 + CRNN (CNN, BiLSTM, CTC)

```text
Container image → YOLOv4 → ROI extraction & preprocessing → CRNN → Container code
```

## 논문 실험 결과

논문 Table 1의 실험 결과입니다.

| Method | Attack success rate (%) | L2 | Modified pixels | Time (s) |
| --- | ---: | ---: | ---: | ---: |
| PGD | 95.00 | 326.64 | 858.88 | 5.45 |
| JSMA | 83.00 | 267.98 | 110.35 | 100.83 |
| Square | 52.00 | 401.00 | 798.38 | 45.34 |
| ZOO | 35.00 | 2,350.00 | 498,450.54 | 7,223.45 |

![Attack success rate](results/figures/paper_comparison.svg)

논문 결과 표에서 PGD로 표시된 행의 성공률이 가장 높았으며, JSMA는 상대적으로 적은 픽셀을 변경하면서 83%의 성공률을 기록했습니다. 공격 성공률뿐 아니라 이미지의 변화량과 실행 시간도 함께 고려해야 함을 확인했습니다.

실험 수치는 논문에 보고된 결과이며 현재 저장소에서 재실행한 결과는 아닙니다. 기법 표기 및 보관 로그와의 차이는 [실험 기록](results/README.md)에 정리했습니다.

## 제공 기능과 실행 방법

| File | Description |
| --- | --- |
| `recognize.py`, `recognizer.py` | YOLOv4 검출과 CRNN 추론. 체크포인트 및 SavedModel 로딩 |
| `annotations.py` | AI Hub JSON 라벨 처리, 일대일 IoU 매칭, 검출 Precision·Recall·F1 |
| `evaluation.py` | 문자 인식 평가. Exact Match Rate, Character Error Rate, ISO Syntax Rate |
| `results/` | 실험 결과 및 그래프 |

Python **3.12**와 TensorFlow 2.20을 권장합니다. Windows CPU 환경에서 테스트했습니다. YOLOv4는 OpenCV DNN의 CPU를 사용하며, TensorFlow가 GPU를 인식하는 환경에서는 CRNN에 `--device gpu`를 지정할 수 있습니다.

```bash
python -m pip install -r requirements.txt
python recognize.py --help
python -m unittest discover -s tests -v
```

저장소는 모델 추론 및 CSV·JSON 기반 오프라인 평가를 제공합니다. 검증에는 합성 CRNN 체크포인트와 SavedModel을 사용했습니다. 실제 연구 가중치의 호환성은 미검증이며 모델 학습은 제공 범위 밖입니다. 데이터와 가중치는 별도로 준비합니다. [데이터 준비](data/README.md) · [모델 실행](models/README.md) · [평가 방법](docs/methodology.md)

## 연구 논문

**적대적 AI 공격 기반 ISO 컨테이너 코드 인식 보안성 강화 솔루션의 구현**

Implementation of a Security-Enhancement Solution for ISO 6346 Container Code Recognition against Adversarial AI Attacks

Seon-Ah Kim, Mi-Ji Kim, So-Hyun Mun, Jae-Yeon Jeong, and Hyun-Joo An. *2025 Annual Conference of KIPS (ACK 2025)*, 32(2), pp. 872–873, 2025년 11월. [학술대회 논문집](https://kiss.kstudy.com/Detail/Ar?key=4210054) · [학술대회 프로그램](https://di0zxmb8pwajl.cloudfront.net/kips/conference/ack2025/ACK_programbook_2025.pdf#page=36).
