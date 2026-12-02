# Container OCR Robustness

2025년 스마트해운물류 × ICT 멘토링 프로젝트에서 진행한 컨테이너 코드 인식 모델의 적대적 공격 실험입니다. 항만에서 촬영한 컨테이너 이미지에 작은 변화가 생겼을 때 ISO 6346 코드 인식 성능이 얼마나 달라지는지 분석했습니다.

## Contribution

- YOLOv4와 CRNN을 결합한 컨테이너 코드 검출 및 문자 인식 파이프라인 구축
- 적대적 공격 기법별 인식 실패율, 교란 크기, 변경 픽셀 수 및 실행 시간 비교
- 공격 효과와 이미지 변화량 사이의 trade-off 분석을 통한 OCR 모델의 취약점 평가

## Experiment

**Dataset:** [AI Hub 커넥티드 항만을 위한 물류 인프라 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523)

크레인에서 촬영한 컨테이너 전면 이미지 31,161장을 대상으로 연구를 진행했으며, 기법별 비교 실험에는 무작위로 선택한 테스트 이미지 100장을 사용했습니다.

**Model:** YOLOv4 + CRNN (CNN, BiLSTM, CTC)

```text
Container image → YOLOv4 → ROI extraction & preprocessing → CRNN → Container code
```

## Results

논문 Table 1의 실험 결과입니다.

| Method | Attack success rate (%) | L2 | Modified pixels | Time (s) |
| --- | ---: | ---: | ---: | ---: |
| PGD | 95.00 | 326.64 | 858.88 | 5.45 |
| JSMA | 83.00 | 267.98 | 110.35 | 100.83 |
| Square | 52.00 | 401.00 | 798.38 | 45.34 |
| ZOO | 35.00 | 2,350.00 | 498,450.54 | 7,223.45 |

![Attack success rate](results/figures/paper_comparison.svg)

PGD는 비교 기법 중 가장 높은 공격 성공률을 보였으며, JSMA는 상대적으로 적은 픽셀을 변경하면서 83%의 성공률을 기록했습니다. 공격 성공률뿐 아니라 이미지의 변화량과 실행 시간도 함께 고려해야 함을 확인했습니다.

실험 수치는 논문에 보고된 결과이며 현재 저장소에서 재실행한 결과는 아닙니다. 기법 표기 및 보관 로그와의 차이는 [실험 기록](results/README.md)에 정리했습니다.

## Code

| File | Description |
| --- | --- |
| `recognize.py`, `recognizer.py` | 컨테이너 코드 검출 및 CRNN 인식 |
| `annotations.py` | AI Hub 라벨 처리 및 매칭 |
| `evaluation.py` | 검출 및 OCR 성능 평가 |
| `results/` | 실험 결과 및 그래프 |

```bash
pip install -r requirements.txt
python recognize.py --help
python -m unittest discover -s tests -v
```

데이터와 가중치는 포함하지 않았습니다. [데이터 준비](data/README.md) · [모델 실행](models/README.md) · [평가 방법](docs/methodology.md)

## Paper

**적대적 AI 공격 기반 ISO 컨테이너 코드 인식 보안성 강화 솔루션의 구현**

Implementation of a Security-Enhancement Solution for ISO 6346 Container Code Recognition against Adversarial AI Attacks

Seon-Ah Kim, Mi-Ji Kim, So-Hyun Mun, Jae-Yeon Jeong, and Hyun-Joo An. ACK 2025, 32(2), pp. 872–873.

[논문](https://kiss.kstudy.com/Detail/Ar?key=4210054)
