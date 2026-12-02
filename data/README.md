# 로컬 OCR 데이터

원 제공처는 [AI Hub 커넥티드 항만을 위한 물류 인프라 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523)입니다. 동양시스템즈 주관 데이터로, JPG/PNG와 위치·클래스·전사 정보를 담은 JSON을 제공합니다. 사용은 AI Hub 신청과 승인 조건을 따릅니다.

- **Manifest 모드** — `image,reference` CSV를 `--manifest`에 전달합니다. 상대 이미지 경로는 CSV 위치 기준입니다. 점수가 가장 높게 남은 BIC 한 곳을 읽습니다.
- **JSON 모드** — `--annotations data/labels/Container/Crane/Front --label-root data/labels --image-root data/images`를 지정합니다. 라벨 루트 기준 상대 경로가 같은 이미지를 찾습니다. `annotations[].bbox`에서 BIC 또는 TYPESIZE의 `points` 네 점과 `text`를 읽습니다.
- **예측 CSV 모드** — `evaluation.py`에 `reference,prediction` CSV를 전달합니다. 빈 예측은 미인식으로 계산합니다.

논문은 Container/Crane/Front 이미지 31,161장과 무작위 테스트 100장을 보고합니다. 보관된 JSMA 로그의 `Front_OK` 표본과 논문 테스트의 정확한 대응은 확인되지 않았습니다. 원본 이미지, 전사값과 상세 로그는 저장소 밖에 보관합니다.
