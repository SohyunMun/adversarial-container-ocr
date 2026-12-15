# 합성 검출·문자 인식 오류 분석

`analysis.py`가 seed 43과 40개 인덱스로 가상 직사각형·문자열을 만들고, 실제 `annotations.py`의 IoU 0.5 매칭과 `evaluation.py`의 편집 지표를 실행합니다. 모델의 이미지 추론 결과가 아닙니다.

| 클래스 | 검출 TP / FP / FN | 중복 FP | 매칭 정답 CER | 전체 정답 CER | 전체 Exact Match |
| --- | ---: | ---: | ---: | ---: | ---: |
| BIC | 33 / 7 / 7 | 7 | 19/182 = 10.44% (33개) | 54/217 = 24.88% (40개) | 35.00% |
| TYPESIZE | 26 / 5 / 14 | 5 | 14/101 = 13.86% (26개) | 70/157 = 44.59% (40개) | 30.00% |

매칭된 영역만의 CER는 정답 영역 매칭에 성공한 문자열로 계산합니다. 전체 정답 CER에는 미검출 정답이 빈 예측으로 포함되어 정답 문자 수만큼 삭제 오류가 늘어납니다. 추가 검출은 Detection FP와 중복 집계에 반영되며, 이 OCR 전체 정답 CER에는 들어가지 않습니다.

![합성 사례의 검출 점수, 평가 범위별 CER, 문자 편집 오류](figures/ocr_analysis.png)

세 오류 종류의 합이 편집 거리와 같습니다. 전체 정답 집계에서 BIC는 삽입 8, 삭제 41, 치환 5이며 TYPESIZE는 삽입 8, 삭제 59, 치환 3입니다. 길이별 표본 수·CER·오류 수는 [보고서 JSON](ocr_report.json), 분류된 집계는 [CSV](recognition_metrics.csv)에 있습니다.

재실행:

```bash
python analysis.py --seed 43 --output outputs/ocr_analysis --figure outputs/ocr_analysis.png
```

실행 출력은 `outputs/`에 두고, 저장소의 PNG는 동일한 합성 집계에서 만든 공유 그래프입니다. 결과 수치를 재생성할 때 `results/recognition_metrics.csv`와 `results/ocr_report.json`을 덮어쓰지 마세요.
