# 컨테이너 코드 인식 강건성 평가

**2025 한이음 드림업 ICT멘토링 공동 프로젝트**<br>
*ISO 6346 Container Code Recognition Robustness Evaluation*

이미지에서 컨테이너 코드 영역을 찾고 문자를 읽는 YOLOv4·CRNN 파이프라인과, 기존 연구의 강건성 결과를 집계·분석하는 도구를 포함합니다. 중심 주제는 일반 OCR 학습이 아니라 검출과 인식이 결합된 시스템의 평가입니다.

**기술 스택** · Python 3.12 · OpenCV DNN · YOLOv4 · TensorFlow 2.20 · tf-keras · CRNN · CTC · Matplotlib

공동 연구 결과는 한국정보처리학회 ACK 2025 논문집에 게재되었습니다. [논문 서지 정보(KISS)](https://kiss.kstudy.com/Detail/Ar?key=4210054) · [ACK 2025 프로그램](https://di0zxmb8pwajl.cloudfront.net/kips/conference/ack2025/ACK_programbook_2025.pdf#page=36)

## 처리 흐름

`prepare_dataset.py`는 로컬 이미지와 JSON 라벨 또는 `image,reference` Manifest를 검증합니다. `recognize.py`는 사용자가 준비한 YOLOv4 설정·가중치와 CRNN 가중치를 불러와 이미지 추론을 실행하며, JSON Annotation이 주어진 경우 검출·인식 평가를 기록합니다. `annotations.py`는 클래스별 IoU 매칭과 검출 지표를, `evaluation.py`는 CER·Exact Match·문자 삽입/삭제/치환을 계산합니다. `analysis.py`와 `visualization.py`는 저장된 집계 결과를 요약하고 그립니다.

코드에는 공격 구현의 참고 자료가 있지만, 이 저장소는 공격 생성·최적화 실행기나 공격 대응 학습 시스템을 제공하지 않습니다. 연구 당시 모델·데이터와 개별 예측 기록도 포함되어 있지 않습니다. 따라서 저장소만으로 논문 실험 전체를 재현하거나 모델 호환성을 검증할 수 없습니다.

## 기존 연구 결과

아래 수치는 논문 결과 CSV에 기록된 값입니다. 원 논문 본문은 FGSM을 언급하지만 표 1은 PGD로 표기하므로 표의 명칭을 그대로 보존했습니다. 두 표기를 같은 실험이라고 단정하지 않습니다. L2와 변경 픽셀 관련 값은 CSV의 논문 보고값이며, 단위와 산출 정의를 별도로 확인하지 못해 재해석하지 않았습니다.

| 논문 표의 방법 | 성공률 | 보고 L2 | 보고 변경 픽셀 값 | 보고 시간(초) |
| --- | ---: | ---: | ---: | ---: |
| PGD | 95% | 326.64 | 858.88 | 5.45 |
| JSMA | 83% | 267.98 | 110.35 | 100.83 |
| Square | 52% | 401.00 | 798.38 | 45.34 |
| ZOO | 35% | 2,350.00 | 498,450.54 | 7,223.45 |

![논문 표 1의 강건성 결과](results/figures/paper_comparison.svg)

![기존 논문 집계와 별도 JSMA 실행 기록](results/figures/robustness_results_ko.png)

별도 JSMA 시간 집계는 Front_OK 100장 중 성공 83장을 대상으로 하며, 전체 표본 평균 260.83초와 성공 표본 평균 284.82초를 기록합니다. 논문의 JSMA 100.83초와 표본·측정 조건을 직접 대응할 근거가 없어 각각 별도 결과로 표시합니다. [결과 정의와 범위](results/README.md)

## 평가 범위와 데이터

저장소의 정적 검증 기능은 입력 경로·JSON·Polygon·클래스·Annotation과 일부 중복 조건을 확인합니다. 추론과 평가 CLI는 필요한 모델 파일이 있을 때 실행할 수 있습니다. 일반 Manifest 추론은 검출 위치 정답을 제공하지 않으므로 검출 성능 평가를 수행하지 않습니다. 실패 상태와 각 평가 분모는 [방법론 문서](docs/methodology.md)에 정의했습니다.

공식 데이터 출처는 [AI Hub 커넥티드 항만을 위한 물류 인프라 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523)입니다. 원본 데이터는 저장소에 없으며, 신청·승인과 이용 조건을 확인한 로컬 사본만 사용해야 합니다. 이 저장소에 실제 연구 모델 가중치가 없어 호환성 검증은 수행하지 않았습니다. 필요한 파일과 입력 형식은 [`data/`](data/README.md)와 [`models/`](models/README.md)를 참고하세요.

## 실행 환경

권장 환경은 Python 3.12입니다. 기본 CPU 검증과 합성 평가에는 `requirements.txt`, Notebook에는 `requirements-notebooks.txt`를 사용합니다. 추론에는 사용자 데이터와 호환되는 YOLOv4·CRNN 파일이 필요합니다. TensorFlow CPU 실행을 기본으로 설명하며 Ubuntu/WSL2나 GPU는 필수가 아닙니다.

데이터 검증 예:

```bash
python prepare_dataset.py --image-root "local/images" --label-root "local/labels" --data-kind approved_local_data
```

Manifest 추론 예:

```bash
python recognize.py --manifest "local/evaluation.csv" --yolo-config "local/yolo.cfg" --yolo-weights "local/yolo.weights" --yolo-names "local/classes.names" --crnn-weights "local/crnn/variables/variables" --data-kind approved_local_data --device cpu
```

모델·데이터 파일을 갖추지 않은 환경에서 가능한 코드 검증은 다음과 같습니다.

```bash
python -m unittest discover -s tests -v
python scripts/execute_notebooks.py
```

프로젝트 구성과 결과 해석은 [아키텍처](docs/architecture.md), [방법론](docs/methodology.md), [결과 안내](results/README.md)를 참고하세요.

## 논문

**적대적 AI 공격 기반 ISO 컨테이너 코드 인식 보안성 강화 솔루션 구현**<br>
김선아, 김미지, 문소현, 정재연, 안현주. *한국정보처리학회 학술대회논문집*, 32권 2호, 872–873쪽, 2025년 11월. [KISS](https://kiss.kstudy.com/Detail/Ar?key=4210054) · [ACK 2025 프로그램](https://di0zxmb8pwajl.cloudfront.net/kips/conference/ack2025/ACK_programbook_2025.pdf#page=36)
