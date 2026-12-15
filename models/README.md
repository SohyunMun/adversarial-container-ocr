# 모델 설정과 실행

저장소에는 YOLOv4 가중치, CRNN 체크포인트 또는 SavedModel이 포함되어 있지 않습니다. 사용 권한이 있는 모델 파일을 로컬에서 준비하고, 모델 형식·레이어·문자 사전 설정이 실제 체크포인트와 맞는지 확인한 뒤 실행하세요. 현재 환경에서는 기존 연구 가중치를 대상으로 한 호환성 검증을 하지 않았습니다.

## YOLOv4

OpenCV DNN Darknet 형식의 `.cfg`, `.weights`, `.names` 파일을 함께 지정합니다. 클래스 이름은 비어 있지 않고 중복되지 않아야 합니다. JSON과 이미지 폴더 추론은 BIC 및 TYPESIZE를 모두 요구하며, Manifest 평가는 BIC를 요구합니다. 필요한 클래스가 모델에 없으면 해당 클래스를 미검출로 처리하지 않고 설정 오류로 중단합니다.

현재 후처리는 OpenCV DNN이 반환한 벡터의 앞 네 좌표와 `detection[5:]`의 최대 클래스 점수를 사용합니다. 이 구현은 `detection[4]` objectness와 클래스 점수를 곱하지 않습니다. 좌표와 점수의 유한성, 출력 필드 수, ROI 경계와 크기를 확인한 뒤 클래스별 NMS를 수행합니다.

## CRNN 입력과 체크포인트

기존 CRNN 추론 입력은 `(N, 375, 75, 1)` 회색조 Tensor이고, CNN·BiLSTM 뒤 `dense2`는 `(N, 93, 38)` 문자 점수를 출력합니다. 구조와 연구 가중치 키 호환성을 보존하기 위해 기존 Layer 이름과 축을 유지합니다. 문자 출력은 `[UNK]`, 숫자 0–9, 영문 대문자 A–Z, CTC blank 순서이며 blank index는 37입니다. OOV 기호는 디코딩 결과에서 제외합니다.

```bash
python recognize.py --images "local/images" --yolo-config "local/yolo.cfg" --yolo-weights "local/yolo.weights" --yolo-names "local/classes.names" --crnn-weights "local/crnn/variables/variables" --data-kind approved_local_data --device cpu
```

`--crnn-weights`는 TensorFlow 체크포인트 접두어 또는 `load_weights`가 읽을 수 있는 가중치 파일입니다. 이전 CLI `--legacy-weights`도 호환 별칭으로 사용할 수 있습니다. 모델이 실제로 로드되어 Forward Pass가 실행되는 것은 합성 테스트 체크포인트로 검증했으며, 이것은 기존 연구 체크포인트 호환성 확인과 다릅니다.

## SavedModel 설정

SavedModel은 `--saved-model`과 JSON 설정을 함께 지정합니다. 정적 이미지 입력의 크기·채널은 SavedModel 서명과 일치해야 합니다. 설정에는 `width`, `height`, `alphabet`, `blank_index`가 필요합니다. 선택 항목은 `signature`, `image_key`, `label_key`, `output_key`, `max_label_length`, `oov_index`, `score_type`입니다. `score_type`은 `probabilities` 또는 `logits`이며, 문자별 점수 출력 Shape은 `(batch, time, len(alphabet)+1)`입니다. 학습 손실 Tensor는 인식 점수로 받지 않습니다. 점수 출력이 모호하거나 키·차원이 설정과 맞지 않으면 중단합니다.

예시 설정의 `alphabet`은 blank를 제외한 각 클래스 기호를 한 글자씩 나열합니다. 실제 SavedModel의 서명 키와 점수 출력 이름을 확인한 뒤 해당 값으로 채우세요. 출력키가 확인되지 않은 상태에서 예시 이름을 그대로 사용하지 마세요.

## 실행 장치

YOLOv4 OpenCV DNN은 CPU를 사용합니다. CRNN 실행 장치는 `--device cpu`, `--device gpu`, `--device auto`로 지정할 수 있습니다. GPU 옵션은 실행 환경의 TensorFlow가 GPU를 노출할 때만 사용할 수 있습니다. 본 작업에서 사용한 Python 3.12·TensorFlow 2.20 환경은 CPU만 노출했습니다.

## WSL2 GPU 학습

TensorFlow 2.11 이후의 Windows 네이티브 TensorFlow는 GPU 실행을 공식 지원하지 않습니다. Windows 10 21H2 이상 또는 Windows 11의 WSL2 Ubuntu 안에서 Linux TensorFlow를 실행하세요. WSL2 GPU 지원은 Windows 드라이버를 공유합니다. WSL 안에 Linux NVIDIA 드라이버를 설치하지 않습니다. [TensorFlow WSL2 설치 안내](https://www.tensorflow.org/install/pip#gpu_support) · [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/) · [Microsoft CUDA on WSL](https://learn.microsoft.com/windows/ai/directml/gpu-cuda-in-wsl)

TensorFlow 2.20의 공식 tested build configuration은 Python 3.9–3.13, CUDA 12.5, cuDNN 9.3입니다. 실제 GPU 환경의 로드 여부는 TensorFlow `build_info`, `nvidia-smi`, 실행 Tensor 장치로 확인해야 하며, 이 버전 조합을 설치했다는 사실만으로 GPU 실행을 보증하지 않습니다.

`environment-gpu.yml`은 WSL/Linux의 `github_env` Conda 환경(Python 3.12)을 정의합니다. Miniforge가 없다면 WSL 안에 설치한 뒤 다음 순서로 의존성을 설치합니다.

```bash
conda env create -f environment-gpu.yml
conda activate github_env
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-gpu.txt
python -m pip install -r requirements.txt -r requirements-notebooks.txt
python -m pip check
nvidia-smi
python -c "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"
python scripts/verify_gpu_runtime.py --batch-size 16 --iterations 3
```

`requirements.txt`는 Windows CPU와 GitHub Actions용 기준 파일입니다. `requirements-gpu.txt`는 같은 TensorFlow 2.20 버전에 CUDA 의존성 extra만 추가합니다. 검증 스크립트는 GPU matmul, CRNN forward, CTC 역전파, 합성 체크포인트 재로딩을 확인하고 동일 모델·입력·Batch Size의 CPU/GPU 학습 Step 시간을 비교합니다. 스크립트가 GPU를 찾지 못하면 비교를 실행하지 않습니다.

일반 문자 영상 규모 실험은 `python -m experiments.scale_training --sizes 500,1500,5000 --epochs 20 --batch-size 16 --patience 5`로 실행합니다. 해당 CLI는 GPU가 감지될 때만 학습 데이터를 생성하고 GPU memory growth를 적용합니다. FP32를 유지하며 mixed precision은 설정하지 않습니다. 체크포인트·history·예측 상세는 로컬 `outputs/`에 기록합니다.

학습 표본 수에 따라 epoch당 step 수와 전체 업데이트 수가 달라지므로 결과는 데이터 규모만의 효과로 해석하지 않습니다. 공유 비교표에는 실제 완료된 실행만 포함합니다.
