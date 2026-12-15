# 시스템 구조

이 저장소의 런타임은 승인된 로컬 이미지·라벨 또는 사용자가 준비한 모델 파일을 입력으로 받습니다. 데이터 검증과 추론은 각각 독립 CLI로 수행하고, 분석용 합성 사례와 기존 집계 분석은 연구 가중치 없이 실행됩니다.

```mermaid
flowchart TD
    A[로컬 이미지 + AI Hub JSON] --> B[prepare_dataset.py]
    A2[Manifest CSV] --> B
    B --> B1[연결·이미지·Polygon 검증]
    B1 --> B2[로컬 JSON·CSV 집계]
    A --> C[recognize.py]
    A2 --> C
    C --> D[OpenCV DNN YOLOv4]
    D --> E[BIC / TYPESIZE ROI]
    E --> F[회전·회색조·크기 조정]
    F --> G[CRNN 문자 점수]
    G --> H[CTC 디코딩]
    H --> I[annotations.py / evaluation.py]
    I --> J[실행별 JSON·CSV]
    K[analysis.py 합성 사례] --> I
    J --> L[visualization.py]
    K --> L
    M[논문 집계 CSV] --> L
```

## 모듈 입력과 출력

| 모듈 | 입력 | 출력 |
| --- | --- | --- |
| `prepare_dataset.py` | 이미지 루트와 JSON 라벨 또는 `image,reference` Manifest | 덮어쓰지 않는 로컬 검증 JSON·CSV |
| `recognize.py` | 이미지·Annotation/Manifest와 사용자가 준비한 YOLO·CRNN 모델 | 실행별 설정, 평가 JSON, 지표·오류 CSV |
| `annotations.py` | JSON Annotation과 검출 박스 | IoU 매칭, Detection 및 단계별 OCR 집계 |
| `evaluation.py` | 참조·예측 문자열 쌍 | Exact Match, CER, 편집 오류와 길이별 집계 |
| `analysis.py` | 결정적 합성 박스와 문자열 | 합성 파이프라인 집계 및 그래프 입력 |
| `visualization.py` | 데이터 검증·평가·논문 집계 JSON/CSV | 공유 가능한 집계 그래프 |
| `experiments/synthetic_text.py` | 일반 영문 단어 영상 생성 규칙 | 소규모 CRNN 학습 로그, 로컬 체크포인트와 Test 집계 |

`recognize.py`에서 `--manifest`는 인식 정답을 평가하지만 위치 정답이 없으므로 Detection 지표를 만들지 않습니다. `--images`는 무라벨 추론 전용이며 Accuracy와 CER를 생성하지 않습니다. Annotation 입력에서만 IoU 기준 matched-only와 전체 정답 OCR 집계를 제공합니다.

실제 AI Hub 모델 학습 경로, 연구 가중치 로딩 호환성 또는 전체 논문 실험 재현을 검증한 것으로 표시하지 않습니다. [평가 정의](methodology.md)
