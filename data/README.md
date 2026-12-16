# 데이터 입력과 사용 조건

공식 출처는 [AI Hub 커넥티드 항만을 위한 물류 인프라 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523)입니다. 페이지에 안내된 신청·승인 및 이용 조건을 확인한 뒤 허가된 로컬 데이터만 사용하세요. 데이터가 존재한다는 사실만으로 재배포 권한을 가정하지 않습니다. 실제 AI Hub 원본 이미지와 Annotation은 이 저장소에 포함되어 있지 않습니다.

## 이미지와 JSON Annotation

지원 이미지 확장자는 JPG, JPEG, PNG, BMP, TIF, TIFF입니다. JSON에는 `annotations` 배열과 각 객체의 `bbox.classid`, `bbox.points`, `bbox.text`가 필요합니다. 대상 클래스는 `BIC`와 `TYPESIZE`입니다. Polygon 좌표는 원본 이미지 기준이며 범위·형상·필수 텍스트 등을 검증합니다. `annotations: []`는 라벨이 없는 이미지로 취급합니다.

이미지와 라벨은 파일 stem을 기준으로 짝을 찾습니다.

```text
local-data/
├── images/Container/Crane/Front/sample.jpg
└── labels/Container/Crane/Front/sample.json
```

```bash
python prepare_dataset.py --image-root "local-data/images" --label-root "local-data/labels" --data-kind approved_local_data
```

## Manifest 입력

문자 인식 평가용 CSV에는 `image,reference`가 필요합니다. 선택 항목인 `split` 열을 넣으면 Train·Validation·Test 간 동일 경로·문자열 중복을 검사합니다.

```csv
image,reference,split
images/sample.jpg,ABCU1234567,test
```

```bash
python prepare_dataset.py --manifest "local-data/evaluation.csv" --data-kind approved_local_data
```

경로·Annotation 유효성 검사는 파일 경로·라벨 규칙을 확인합니다. 동일 경로·문자열 검사나 파일 해시 비교만으로 재인코딩된 이미지 중복을 모두 찾을 수 없고, 환자·촬영 단위 독립성도 보장하지 않습니다. 분할은 사용자가 관리하고 분할 기준을 별도로 기록해야 합니다.

검증 산출물에는 로컬 입력 경로나 파일명이 들어갈 수 있으므로 `outputs/dataset_validation/`에 생성된 JSON·CSV를 원격에 올리지 마세요. 요약과 제외된 표본 수뿐 아니라 `image_error`, `invalid_annotation`, `image_missing`, `label_missing` 등 상태별 수를 함께 살펴보세요.
