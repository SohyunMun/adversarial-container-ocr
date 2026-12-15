# 컨테이너 코드 인식 및 OCR 강건성 평가

**2025년 스마트해운물류 × ICT 멘토링 공동 프로젝트**

이미지에서 BIC·TYPESIZE 영역을 검출하고 문자열을 읽는 오프라인 Computer Vision 파이프라인입니다. OpenCV DNN YOLOv4 검출 결과를 CRNN과 CTC 디코더에 전달하며, 검출 성능과 문자 인식 성능을 분리해 집계합니다.

**기술 스택** · Python 3.12 · OpenCV DNN · YOLOv4 · TensorFlow 2.20 · tf-keras · CRNN · CTC · Matplotlib

## 처리 흐름과 기능

이미지·라벨 → 데이터 검증 → YOLOv4 영역 검출 → ROI 회색조 전처리 → CRNN 점수 → CTC 디코딩 → 단계별 평가 → 분석 그래프

- `prepare_dataset.py`: 이미지와 JSON 또는 Manifest를 검증하고 로컬 JSON·CSV 집계 보고서를 생성합니다. 손상 이미지, 누락·중복 연결, Annotation 구조, Polygon, 전사 문자열, 분할 중복을 확인합니다.
- `recognize.py`: YOLO와 문자 인식기를 실행마다 한 번 로드해 이미지 추론, Manifest 평가 또는 AI Hub JSON 평가를 수행합니다. 실행별 결과는 `outputs/runs/<실행 ID>/`에 저장합니다.
- `annotations.py`: 클래스별 IoU 임계값 매칭, TP·FP·FN, 평균 매칭 IoU, 중복 검출과 전체 정답 기준 OCR을 집계합니다.
- `evaluation.py`: Exact Match Rate, micro CER, 편집 거리, 삽입·삭제·치환, 문자열 길이별 지표를 계산합니다.
- `recognizer.py`: 기존 CRNN 토폴로지, TensorFlow 체크포인트 및 설정을 사용하는 SavedModel을 로드하고 CTC를 디코딩합니다.
- `analysis.py`, `visualization.py`: 합성 평가 사례와 공개 가능한 집계를 분석하고 데이터 종류에 맞는 그래프를 생성합니다.

정답이 있는 JSON 평가는 **매칭된 정답만의 OCR**과 **미검출을 빈 문자열로 포함한 전체 정답 OCR**을 구분합니다. 검출되지 않은 정답은 OCR 전체 정답 집계에서 삭제 오류가 됩니다. 검출되지 않은 추가 영역은 FP로 따로 보고하며, 전체 파이프라인 오류를 하나의 CER로 모두 나타내지는 않습니다. IoU 매칭 결과는 지정된 임계값의 지표이며 AP 또는 mAP가 아닙니다.

## 평가 예시

![합성 박스와 문자열에 대한 단계별 OCR 평가](results/figures/ocr_analysis.png)

위 그래프는 seed 43으로 만든 가상 박스·문자열 40개 사례의 집계이며 실제 이미지, 실제 모델 추론 또는 논문 실험 결과가 아닙니다. BIC의 CER는 매칭 정답 기준 10.44%, 전체 정답 기준 24.88%입니다. 클래스별 표본 수와 오류 유형은 [합성 평가 분석](results/recognition_analysis.md)에서 확인할 수 있습니다.

## 데이터 준비

공식 데이터 출처는 [AI Hub 커넥티드 항만을 위한 물류 인프라 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523)입니다. 원본 데이터는 저장소에 포함하지 않습니다. 신청·승인 및 사용 조건을 확인한 로컬 데이터만 지정하세요. JSON 라벨은 `annotations[].bbox.classid`, `points`, `text` 구조를 사용합니다. 자세한 입력 규격은 [데이터 안내](data/README.md)에 있습니다.

AI Hub 이미지와 라벨 디렉터리 검증:

```bash
python prepare_dataset.py --image-root "local/images" --label-root "local/labels" --data-kind approved_local_data
```

`image,reference` 열이 있는 Manifest 검증:

```bash
python prepare_dataset.py --manifest "local/evaluation.csv" --data-kind approved_local_data
```

보고서는 덮어쓰지 않도록 `outputs/dataset_validation/<실행 ID>/`에 생성됩니다. 표본 경로와 상세 오류는 로컬 결과에 남기므로 Git에 추가하지 마세요. 이미지와 라벨은 상대 경로와 파일 stem으로 일대일 연결합니다.

## 모델 추론과 평가

실행에는 사용 권한이 있는 YOLOv4 `.cfg`, `.weights`, `.names`와 CRNN TensorFlow 체크포인트 또는 지원 가능한 SavedModel이 필요합니다. 모델 파일은 저장소에 포함하지 않으며 실제 연구 체크포인트의 호환성 검증을 수행하지 않았습니다. YOLOv4는 OpenCV DNN CPU에서 실행됩니다. CRNN은 기본 CPU이며 현재 검증 환경의 TensorFlow는 GPU 장치를 노출하지 않았습니다.

체크포인트를 이용한 무라벨 이미지 추론:

```bash
python recognize.py --images "local/images" --yolo-config "local/yolo.cfg" --yolo-weights "local/yolo.weights" --yolo-names "local/classes.names" --crnn-weights "local/crnn/variables/variables" --data-kind approved_local_data --device cpu
```

정답 문자열 Manifest 평가:

```bash
python recognize.py --manifest "local/evaluation.csv" --yolo-config "local/yolo.cfg" --yolo-weights "local/yolo.weights" --yolo-names "local/classes.names" --crnn-weights "local/crnn/variables/variables" --data-kind approved_local_data --device cpu
```

Manifest 평가에는 이미지 경로와 참조 문자열이 필요하지만 위치 라벨이 없으므로 검출 정밀도나 IoU 매칭 성능을 계산하지 않습니다. 정답 없는 추론에는 정확도와 CER를 기록하지 않습니다. JSON 위치 라벨 평가에는 `--annotations`, `--label-root`, `--image-root`를 함께 지정합니다. SavedModel은 `--saved-model` 및 `--recognizer-config`로 선택합니다. 모든 옵션은 `python recognize.py --help`를 확인하세요.

실행별 `experiment_config.json`, `evaluation.json`, 검출·인식 지표 CSV, `processing_summary.csv` 및 오류 CSV는 무작위 실행 ID의 로컬 디렉터리에 저장됩니다. 이미지·라벨 입력 문제는 모델 지표 분모에서 제외하고, 검출·인식 실행 예외는 빈 예측으로 포함합니다. 상태별 제외 수와 분모는 JSON·CSV에 기록하며 자세한 정의는 [평가 방법](docs/methodology.md#처리-실패와-평가-분모)을 참조하세요. 개별 경로와 예측을 포함할 수 있으므로 원격에 올리지 않습니다.

## 합성 문자 영상 학습 예제

일반 영문 단어로 작은 Train·Validation·Test 분할을 만들고 기존 CRNN의 CTC 학습 그래프를 실행합니다. 문자열은 분할 간 겹치지 않으며 Validation CER가 가장 낮은 epoch를 선택한 뒤 Test를 한 번 평가합니다.

```bash
python train_recognizer.py --epochs 2 --batch-size 8 --seed 43
```

가중치 및 상세 실행 로그는 `outputs/synthetic_training/<실행 ID>/`에 저장됩니다. 공유 집계는 [합성 OCR 학습 결과](results/README.md#일반-합성-문자-영상-학습)에 안내합니다. 이 실험은 일반 문자열 영상에서 학습 연결을 확인하는 예제이며 연구 데이터나 컨테이너 OCR 성능을 나타내지 않습니다.

## GPU 학습 규모 비교

WSL2의 TensorFlow GPU 검증이 완료된 환경에서는 기존 CRNN으로 Train 500·1,500·5,000개와 공통 Validation·Test 각 1,000개의 일반 합성 영문 문자열 실험을 실행할 수 있습니다.

```bash
python experiments/scale_training.py --output outputs --epochs 20 --batch-size 16 --patience 5 --seed 43
```

각 규모는 Validation CER로 체크포인트를 선택하고 별도 프로세스에서 Test를 평가합니다. 세 실행이 같은 seed와 분할 manifest를 공유하며 모두 완료된 경우에만 성능·loss 집계와 한국어 그래프를 `results/`에 생성합니다. 학습 가중치와 개별 예측은 로컬 `outputs/`에만 저장합니다. GPU 실험 결과가 아직 완료되지 않았으므로 현재 저장소에는 규모별 성능 수치를 보고하지 않습니다. 기존 24/8/8 CPU Smoke Test 결과는 별도 실행 예제로 유지합니다.

## 기존 연구 결과

공동 연구의 논문은 한국정보처리학회 ACK 2025 논문집에 게재되었습니다. 논문 표 1은 PGD 성공률 95%, JSMA 83%를 보고합니다. 본문 설명의 FGSM과 표의 PGD 표기는 다르며, 두 표기가 같은 실험이라는 근거가 없어 표의 기법명을 그대로 유지합니다.

![기존 논문과 별도 JSMA 실행 집계](results/figures/robustness_results_ko.png)

논문 JSMA 평균 시간은 100.83초입니다. 별도 실행 CSV는 100장 전체 평균 260.83초, 성공 83장 평균 284.82초로 따로 표시합니다. 이 값은 측정 조건과 표본 대응이 확인되지 않아 직접 비교하지 않습니다. 기존 결과 정의는 [실험 결과 안내](results/README.md)를 참조하세요.

**논문** · 적대적 AI 공격 기반 ISO 컨테이너 코드 인식 보안성 강화 솔루션 구현<br>
*Implementation of a Security-Enhancement Solution for ISO 6346 Container Code Recognition against Adversarial AI Attacks*<br>
김선아 (Seon-ah Kim), 김미지 (Mi-ji Kim), 문소현 (So-hyun Mun), 정재연 (Jae-yeon Jeong), 안현주 (Hyun-joo An). *한국정보처리학회 학술대회논문집*, 32권 2호, 872–873쪽, 2025년 11월. [KISS 서지 정보](https://kiss.kstudy.com/Detail/Ar?key=4210054) · [ACK 2025 프로그램](https://di0zxmb8pwajl.cloudfront.net/kips/conference/ack2025/ACK_programbook_2025.pdf#page=36)

## 개발 환경과 검증

Python 3.12, TensorFlow 2.20 및 OpenCV 5.1에서 CPU 검증했습니다. 기본 의존성은 `requirements.txt`, Notebook 도구는 `requirements-notebooks.txt`에 있습니다.

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-notebooks.txt
python -m unittest discover -s tests -v
python analysis.py --seed 43 --output outputs/ocr_analysis --figure outputs/ocr_analysis.png
python scripts/execute_notebooks.py
```

Notebook은 데이터 검증, CRNN 추론 인터페이스, 단계별 합성 오류 분석, 기존 논문 집계를 각각 실행합니다. 실제 데이터나 연구 가중치 없이 실행할 수 있도록 구성했습니다.

## WSL2 GPU 실행

TensorFlow 2.11 이후 Windows 네이티브 환경은 공식 GPU 실행 대상이 아니므로 CUDA GPU 학습은 WSL2/Linux에서 실행합니다. TensorFlow 2.20의 공식 tested build configuration은 CUDA 12.5 및 cuDNN 9.3이며, `tensorflow[and-cuda]` extra로 런타임 라이브러리를 설치합니다. [TensorFlow 설치 안내](https://www.tensorflow.org/install/pip) · [TensorFlow 2.20 build configuration](https://www.tensorflow.org/install/source#gpu)

WSL2 Ubuntu와 Miniforge가 준비된 뒤 프로젝트에서 실행합니다. Windows NVIDIA 드라이버를 공유하며 Linux NVIDIA 드라이버를 WSL 안에 설치하지 않습니다.

```bash
conda env create -f environment-gpu.yml
conda activate github_env
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-gpu.txt
python -m pip install -r requirements.txt -r requirements-notebooks.txt
python -m pip check
nvidia-smi
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
python scripts/verify_gpu_runtime.py --batch-size 16 --iterations 3
python -m experiments.scale_training --sizes 500,1500,5000 --epochs 20 --batch-size 16 --patience 5
```

GPU 규모 실험은 TensorFlow가 GPU를 노출하지 않으면 즉시 중단하며 CPU로 자동 대체하지 않습니다. 세 규모는 같은 CRNN 초기화 seed, Validation/Test 집합, optimizer, batch size와 최대 epoch를 사용하고 작은 Train은 큰 Train의 앞부분입니다. GPU 메모리 growth를 적용하고, 각 실험의 최적 Validation 체크포인트를 다시 로드해 Test를 평가합니다. 대규모 실행은 WSL2 GPU 환경에서만 수행하세요.

Train 규모에 따라 epoch당 학습 step 수와 전체 업데이트 횟수가 달라집니다. 결과는 데이터 규모와 최적화 업데이트 수가 함께 달라지는 비교로 해석하며, 데이터 규모만의 인과 효과로 단정하지 않습니다. 실행 이력은 `outputs/`에만 저장하고, Notebook은 완료된 GPU 실험의 집계만 선택해 그래프로 표시합니다.

## 주요 파일

```text
prepare_dataset.py       로컬 데이터·라벨 검증과 분포 집계
recognize.py             검출·인식 추론과 평가 실행
recognizer.py            CRNN 구성, 체크포인트 로딩, CTC 디코딩
annotations.py           AI Hub JSON, IoU 매칭, 단계별 집계
evaluation.py            OCR 편집 지표
analysis.py              결정적 합성 박스·문자열 사례
visualization.py         데이터·평가·연구 그래프
experiments/             소규모 일반 OCR 학습 예제
docs/                    시스템 구조 및 평가 방법
notebooks/               실행 가능한 분석 Notebook
results/                 공개 가능한 합성 집계 및 기존 논문 결과
tests/                   단위·회귀 테스트
```
