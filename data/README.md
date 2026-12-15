# 데이터 입력 및 검증

## 데이터 출처와 이용 조건

데이터 출처는 [AI Hub 커넥티드 항만을 위한 물류 인프라 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523)입니다. AI Hub 설명에 따르면 이미지와 JSON 라벨을 제공하며, 신청 시 데이터의 사용 조건과 승인 범위를 확인해야 합니다. 저장소에는 원본 데이터와 개별 식별 문자를 포함하지 않습니다. 데이터의 권리나 재배포 허용 범위는 이 문서에서 별도로 확정하지 않습니다.

## 이미지와 JSON 라벨

지원 이미지 형식은 JPG, JPEG, PNG, BMP, TIF, TIFF이며 확장자 대소문자를 구분하지 않습니다. JSON 라벨은 `annotations` 배열 안의 객체별 `bbox`에 `classid`, 네 쌍의 `points`, `text`를 둡니다. 프로젝트 평가 대상 클래스는 다음 두 가지입니다.

- `BIC`: 컨테이너 식별 문자열 영역
- `TYPESIZE`: 크기·형식 문자열 영역

Polygon 좌표는 이미지 안의 유한한 숫자 좌표이고, 정점은 경계를 따라 일관되게 나열되어야 합니다. 면적이 0인 다각형, 자기 교차, 이미지 경계 밖 좌표, 비어 있는 전사, 중복 Annotation은 오류로 기록하고 해당 표본의 유효 집계에서 제외합니다. 지원하지 않는 클래스는 경고와 개수로 남기며 BIC·TYPESIZE 성능에 포함하지 않습니다. 비어 있는 `annotations: []`는 구조가 정상인 빈 라벨로 구분합니다.

JSON과 이미지는 루트 아래 상대 디렉터리와 파일 stem으로 연결합니다. 동일 stem에 여러 지원 이미지가 있거나 이미지·라벨이 한쪽에만 있으면 검증 오류입니다.

```text
local-data/
├── images/Container/Crane/Front/sample.jpg
└── labels/Container/Crane/Front/sample.json
```

## 데이터 검증

```bash
python prepare_dataset.py \
  --image-root "local-data/images" \
  --label-root "local-data/labels" \
  --data-kind approved_local_data
```

이미지만 있는 데이터도 `--image-root`로 검사할 수 있습니다. Manifest 입력은 `image,reference` 열이 필요하며, 선택적으로 `split` 열을 두어 Train·Validation·Test 사이 같은 파일의 중복을 확인할 수 있습니다.

```csv
image,reference,split
images/sample.jpg,ABCU1234567,test
```

```bash
python prepare_dataset.py --manifest "local-data/evaluation.csv" --data-kind approved_local_data
```

이미지 경로는 Manifest 파일이 있는 디렉터리를 기준으로 합니다. 동일 이미지 중복 행과 분할 간 파일 경로 중복은 오류입니다. 파일 경로 기반 검사는 동일 파일의 다른 복사본이나 사람 단위 중복을 찾아내지 않으며, 환자·촬영 단위 독립성 같은 보장은 하지 않습니다.

실행 결과는 덮어쓰지 않는 `outputs/dataset_validation/<실행 ID>/`에 저장됩니다. JSON에는 입력 위치, 표본별 상태, 이미지 크기, 클래스별 유효 영역 수와 오류·경고가 기록됩니다. CSV에는 이미지 크기, 클래스 집계, 표본 상태, 오류와 경고가 들어갑니다. 이 결과는 로컬 전용이며 경로와 원본 정보를 검토하지 않고 공유하지 마세요.

## 데이터 분포 해석

클래스별 영역 수, 전사 길이, Polygon 넓이·가로세로 비율 및 이미지 크기는 실제로 전달한 유효 로컬 표본에서 계산됩니다. 저장소에 있는 합성 OCR 집계는 평가 코드 예제이며 AI Hub의 데이터 통계를 나타내지 않습니다.
