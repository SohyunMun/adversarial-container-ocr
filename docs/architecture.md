# 시스템 구성

저장소는 입력 데이터로 실행하는 OCR 검증 흐름과 기존 결과를 분석하는 흐름을 구분합니다. 기존 결과 분석은 모델 추론이나 공격 실행을 호출하지 않습니다.

```mermaid
flowchart TD
    A[로컬 이미지와 JSON Annotation] --> B[prepare_dataset.py]
    M[image,reference Manifest] --> B
    B --> C[입력·라벨 검증 보고서]
    A --> D[recognize.py]
    M --> D
    Y[사용자 YOLOv4 파일] --> D
    Cn[사용자 CRNN 파일] --> D
    D --> E[OpenCV DNN YOLOv4]
    E --> F[BIC / TYPESIZE ROI]
    F --> G[회전·회색조·크기 조정]
    G --> H[CRNN 및 CTC 디코딩]
    H --> I[annotations.py / evaluation.py]
    I --> J[실행별 JSON·CSV]
    S[합성 상자·문자열] --> K[analysis.py]
    K --> I
    R[기존 논문·JSMA 집계 CSV] --> V[visualization.py]
    I --> V
```

## 모듈 역할

| 모듈 | 입력 | 역할 |
| --- | --- | --- |
| `prepare_dataset.py` | 로컬 이미지와 JSON 또는 `image,reference` Manifest | 경로, 이미지, Annotation, Polygon을 검사하고 로컬 보고서를 작성. Manifest에서는 정규화 경로 중복 행과 분할 간 경로 중복만 검사 |
| `recognize.py` | 이미지·Annotation 또는 Manifest와 사용자가 준비한 모델 파일 | 추론 및 실행별 JSON·CSV 기록 |
| `annotations.py` | JSON Annotation, 검출기, 문자 인식기 | IoU 매칭, Detection 지표, 매칭된 문자와 전체 정답 기준 OCR 지표 |
| `evaluation.py` | 정답·예측 문자열 | Exact Match, CER, 문자 편집 수와 길이별 통계 |
| `analysis.py` | 고정 seed의 합성 상자·문자열 사례 | 실제 Annotation 매칭·OCR 지표 코드를 호출해 합성 평가 JSON·CSV 생성 |
| `visualization.py` | 평가 보고서, 기존 논문 및 별도 실행 CSV | 이미 계산된 집계를 그래프로 표시. 평가 계산이나 공격 실행은 하지 않음 |
| `experiments/synthetic_text.py` | 일반 영문 문자 합성 규칙 | 별도 소규모 CRNN 소프트웨어 검증 예제 |

## 실행 범위

Manifest의 `image,reference` 입력은 문자열 인식 지표에 필요한 정답만 제공합니다. 이 경로에서는 검출 위치 정답이 없으므로 Detection Precision·Recall·F1이나 IoU를 계산하지 않습니다. 이미지와 Annotation을 함께 제공할 때는 IoU 매칭 결과를 이용해 검출 및 OCR 통계를 계산합니다.

논문 집계 분석 경로는 저장소의 기존 CSV를 읽어 표시합니다. `analysis.py`는 논문 CSV를 읽지 않으며, 결정적인 합성 사례로 평가 알고리즘을 검증합니다. 개별 입력의 논문 결과 재생성, 공격 실행, 연구 당시 모델의 호환성 검증은 포함하지 않습니다. 현재 저장소에 실제 연구 데이터와 가중치가 없으므로 해당 기능을 수행했다고 주장하지 않습니다. [평가 범위와 실패 상태](methodology.md)
