# OCR 단계별 오류 분석

seed 43으로 이미지 40장 분량의 가상 사례를 구성했습니다. 사례마다 두 클래스에 가상 문자열과 사각형을 하나씩 배정하고, 누락·중복·문자 오류를 생성했습니다. 라벨과 후보를 같은 클래스에서 IoU 0.5 이상으로 일대일 매칭했습니다. 모델 추론 대신 생성한 후보와 문자열로 평가 집계의 동작을 확인했습니다.

| 클래스 | TP / FP / FN | 매칭된 정답의 CER | 미검출을 포함한 CER |
| --- | ---: | ---: | ---: |
| BIC | 33 / 7 / 7 | 10.4% | 24.9% |
| TYPESIZE | 26 / 5 / 14 | 13.9% | 44.6% |

매칭된 정답만 집계하면 검출 누락에 따른 삭제 오류가 빠집니다. 편집 거리는 최소 비용이 같을 때 대각선(문자 일치·치환), 삭제, 삽입 순으로 정렬합니다. 세 오류 수의 합을 전체 참조 문자 수로 나눠 CER를 계산합니다. 길이별 지표는 JSON에서 확인할 수 있습니다. 이 데이터는 실제 식별자 형식 검증에 사용하지 않습니다.

![합성 OCR의 검출 후 CER와 전체 CER, 문자 오류 유형](figures/ocr_analysis.png)

[지표 CSV](recognition_metrics.csv) · [클래스·길이별 결과 JSON](ocr_report.json)

```bash
python analysis.py --seed 43 --output outputs/ocr_analysis --figure outputs/ocr_analysis.png
```
