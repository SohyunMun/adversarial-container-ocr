# 컨테이너 코드 인식 강건성 평가

*ISO 6346 Container Code Recognition Robustness Evaluation*

ACK 2025 프로그램에 **스마트해운물류 × ICT멘토링-학부생논문** 트랙으로 수록된 공동 연구입니다. 컨테이너 코드 인식 시스템의 보안성과 강건성을 살펴보고, YOLOv4 검출과 CRNN 문자 인식으로 이어지는 파이프라인 및 검출·인식 단계별 평가 방법을 다룹니다.

**기술 스택** · Python 3.12 · OpenCV DNN · YOLOv4 · TensorFlow 2.20 · tf-keras · CRNN · CTC · Matplotlib

공동 연구 논문: [적대적 AI 공격 기반 ISO 컨테이너 코드 인식 보안성 강화 솔루션 구현](https://kiss.kstudy.com/Detail/Ar?key=4210054) · [ACK 2025 프로그램](https://di0zxmb8pwajl.cloudfront.net/kips/conference/ack2025/ACK_programbook_2025.pdf#page=36)

## 시스템 흐름

```mermaid
flowchart LR
    A[이미지와 JSON Annotation] --> B[데이터·Annotation 검증]
    A --> C[YOLOv4 검출]
    D[image,reference Manifest] --> C
    E[사용자가 준비한 모델 파일] --> C
    C --> F[ROI 전처리]
    F --> G[CRNN·CTC 문자 인식]
    G --> H[IoU 검출 평가·문자열 평가]
    H --> I[실행별 JSON·CSV]
    J[합성 상자·문자열] --> K[평가 코드 검증]
    L[기존 논문·별도 실행 CSV] --> M[집계 시각화]
```

현재 저장소는 OCR 추론·평가 코드, 결정적인 합성 입력을 이용한 평가 알고리즘 검증, CRNN 인터페이스 점검, 기존 강건성 연구 집계를 제공합니다. 실제 연구 데이터·가중치·개별 예측 기록, 공격 생성·최적화 실행기, 공격 대응 학습 시스템은 포함하지 않으며 논문 실험 전체의 재현 환경도 아닙니다.

## 기존 강건성 연구 결과

아래 수치는 논문 결과 CSV에 기록된 값입니다. 논문 본문은 FGSM을 언급하지만 표 1은 PGD로 표기하므로 표의 명칭을 그대로 보존합니다. L2와 변경 픽셀 관련 값은 논문 보고값이며, 단위와 산출 정의를 확인하지 못해 재해석하지 않았습니다.

| 논문 표의 방법 | 성공률 | 보고 L2 | 보고 변경 픽셀 값 | 보고 시간(초) |
| --- | ---: | ---: | ---: | ---: |
| PGD | 95% | 326.64 | 858.88 | 5.45 |
| JSMA | 83% | 267.98 | 110.35 | 100.83 |
| Square | 52% | 401.00 | 798.38 | 45.34 |
| ZOO | 35% | 2,350.00 | 498,450.54 | 7,223.45 |

![기존 논문 집계와 별도 JSMA 실행 기록](results/figures/robustness_results_ko.png)

별도 JSMA 시간 집계는 Front_OK 100장 중 성공 83장을 대상으로 합니다. 전체 표본 평균 260.83초와 성공 표본 평균 284.82초는 논문의 JSMA 100.83초와 표본·측정 조건을 대응할 근거가 없어 별도 결과로 표시합니다. [결과 정의와 범위](results/README.md)

## 합성 입력을 이용한 평가 코드 검증

다음 그래프는 seed 43으로 생성한 합성 상자·문자열 사례를 실제 IoU 매칭과 OCR 평가 코드에 입력한 결과입니다. 컨테이너 이미지나 모델 추론 결과가 아닙니다.

![합성 사례를 이용한 단계별 OCR 평가 코드 검증](results/figures/ocr_analysis.png)

## 데이터와 평가 범위

공식 데이터 출처는 [AI Hub 커넥티드 항만을 위한 물류 인프라 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523)입니다. 원본 데이터는 저장소에 없으며, 신청·승인과 이용 조건을 확인한 로컬 사본만 사용해야 합니다. Manifest 검증은 정규화한 이미지 경로의 중복 행과 분할 간 경로 중복을 확인하지만 정답 문자열이나 이미지 콘텐츠 해시를 비교하지 않습니다. 따라서 서로 다른 파일명으로 저장한 동일 영상 또는 표본의 분할 독립성을 보장하지 않습니다. 상세 범위는 [데이터 안내](data/README.md)와 [평가 방법](docs/methodology.md)에 설명되어 있습니다.

JSON Annotation이 있으면 IoU 기준 Detection 지표와 OCR 지표를 계산합니다. `image,reference` Manifest는 문자열 정답만 제공하므로 검출 성능은 평가하지 않습니다. 이미지 처리 실패, 잘못된 Annotation, 검출 실패 및 인식 실패의 처리와 분모는 [방법론 문서](docs/methodology.md)에 정의했습니다.

## 실행 환경

Python 3.12 가상환경을 권장합니다. 기본 검증은 CPU에서 실행할 수 있으며 GPU나 WSL2는 필수가 아닙니다.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r requirements-notebooks.txt
python -m pip check
```

## 빠른 실행

이미지와 JSON Annotation 검증:

```bash
python prepare_dataset.py --image-root "local/images" --label-root "local/labels" --data-kind approved_local_data
```

사용자가 준비한 YOLOv4 및 CRNN 모델로 Manifest를 추론하려면:

```bash
python recognize.py --manifest "local/evaluation.csv" --yolo-config "local/yolo.cfg" --yolo-weights "local/yolo.weights" --yolo-names "local/classes.names" --crnn-weights "local/crnn/variables/variables" --data-kind approved_local_data --device cpu
```

모델 인터페이스 점검에는 학습 가중치가 필요하지 않습니다. 합성 평가 예시와 단위 테스트는 다음 명령으로 실행할 수 있습니다.

```bash
python analysis.py --seed 43 --output outputs/ocr_analysis --figure outputs/ocr_analysis.png
python -m unittest discover -s tests -v
python scripts/execute_notebooks.py
```

## 프로젝트 구성

| 경로 | 역할 |
| --- | --- |
| `prepare_dataset.py`, `annotations.py` | 로컬 이미지·Annotation 검증, IoU 매칭 및 Detection 평가 |
| `recognize.py`, `recognizer.py`, `evaluation.py` | YOLOv4·CRNN 추론, CTC 디코딩 및 OCR 지표 계산 |
| `analysis.py`, `visualization.py` | 합성 평가 사례 실행 및 기존 집계 그래프 생성 |
| `experiments/synthetic_text.py` | 일반 영문 문자열을 이용한 소규모 CRNN 코드 경로 Smoke Test |
| `data/`, `models/`, `results/` | 입력 조건, 모델 파일 요구사항 및 연구 집계 안내 |

## 분석 Notebook

| Notebook | 목적 |
| --- | --- |
| [01_data_analysis](notebooks/01_data_analysis.ipynb) | Annotation과 임시 검증 입력의 처리 상태 확인 |
| [02_ocr_pipeline](notebooks/02_ocr_pipeline.ipynb) | CRNN Forward Pass, CTC 및 체크포인트 인터페이스 점검 |
| [03_error_analysis](notebooks/03_error_analysis.ipynb) | 합성 사례에서 Detection·OCR 지표 재계산 |
| [04_robustness_analysis](notebooks/04_robustness_analysis.ipynb) | 기존 논문 및 별도 JSMA 집계 분석 |

## 논문

**적대적 AI 공격 기반 ISO 컨테이너 코드 인식 보안성 강화 솔루션 구현**

*Implementation of a Security-Enhancement Solution for ISO 6346 Container Code Recognition against Adversarial AI Attacks*

김선아, 김미지, 문소현, 정재연, 안현주. *한국정보처리학회 학술대회논문집*, 32권 2호, 872–873쪽, 2025년 11월. [KISS 서지 정보](https://kiss.kstudy.com/Detail/Ar?key=4210054)
