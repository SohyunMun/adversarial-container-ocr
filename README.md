# 컨테이너 OCR 강건성 평가 | Container OCR Robustness

컨테이너 영상에서 문자 영역을 찾고 문자열을 읽는 오프라인 파이프라인입니다. YOLOv4가 검출한 영역을 CRNN에 전달하며, 검출과 문자 인식을 따로 평가해 어느 단계에서 오류가 발생하는지 구분합니다. 2025년 스마트해운물류 × ICT 멘토링 공동 프로젝트로 진행했습니다.

**기술 스택** · OpenCV DNN, YOLOv4, TensorFlow, CRNN, CTC, Matplotlib

## 검출부터 문자열까지

영상 → YOLOv4 → BIC·TYPESIZE 영역 → 회전·리사이즈 → CRNN → CTC 디코딩

- `recognize.py`가 검출·영역 전처리를 담당합니다. `recognizer.py`의 CNN·BiLSTM이 문자 점수를 만들고 CTC가 문자열로 변환합니다. TensorFlow 체크포인트와 SavedModel을 지원합니다.
- `annotations.py`는 클래스별 IoU 일대일 매칭으로 TP·FP·FN과 중복 검출, 평균 매칭 IoU를 계산합니다. `evaluation.py`는 Exact Match Rate, CER와 삽입·삭제·치환, 길이별 지표를 집계합니다.
- JSON 라벨 모드는 매칭된 정답에서의 인식과 미검출을 포함한 전체 인식을 각각 보고합니다. 이미지 CSV(Manifest)와 예측 결과 CSV도 지원합니다.

[평가 방법과 모델 구조](docs/methodology.md) · [AI Hub 데이터 준비](data/README.md) · [모델 실행](models/README.md)

## 실행과 결과

Python 3.12 및 TensorFlow 2.20 기준입니다. OpenCV DNN은 CPU에서 실행합니다. CRNN은 지원 환경에서 GPU를 지정할 수 있습니다.

```bash
python -m pip install -r requirements.txt
python recognize.py --help
python analysis.py --figure outputs/ocr_analysis.png
python -m unittest discover -s tests -v
```

가상 박스와 문자열 40장 분량을 평가했습니다. BIC에 대응하는 가상 문자열의 CER는 매칭된 표본에서 10.4%, 미검출을 포함한 전체에서 24.9%였습니다. 두 집계는 분모가 다르며 결과는 검출기·인식기의 실제 정확도를 나타내지 않습니다. [평가 결과와 그래프](results/recognition_analysis.md) · [Notebook](notebooks/ocr_analysis.ipynb)

공동 프로젝트에서는 [AI Hub 커넥티드 항만을 위한 물류 인프라 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523)로 OCR의 입력 변화에 대한 강건성을 비교했습니다. [기존 집계 결과](results/README.md)

## 프로젝트 성과

2025년 스마트해운물류 × ICT 멘토링 공동 프로젝트의 컨테이너 코드 인식 강건성 평가를 한국정보처리학회 ACK 2025 논문집에 게재했습니다.

**적대적 AI 공격 기반 ISO 컨테이너 코드 인식 보안성 강화 솔루션의 구현**

Implementation of a Security-Enhancement Solution for ISO 6346 Container Code Recognition against Adversarial AI Attacks

Seon-Ah Kim, Mi-Ji Kim, So-Hyun Mun, Jae-Yeon Jeong, and Hyun-Joo An. *2025 Annual Conference of KIPS (ACK 2025)*, 32(2), pp. 872–873, 2025년 11월. [학술대회 논문집](https://kiss.kstudy.com/Detail/Ar?key=4210054) · [학술대회 프로그램](https://di0zxmb8pwajl.cloudfront.net/kips/conference/ack2025/ACK_programbook_2025.pdf#page=36).
