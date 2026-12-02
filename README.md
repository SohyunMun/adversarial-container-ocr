# Container OCR Robustness Research

## Project Overview

This joint 2025 Smart Maritime Logistics × ICT Mentoring project studied the robustness of ISO 6346 container-code recognition. The repository records the research results and provides offline clean detection, recognition, and accuracy evaluation.

## Research Paper

**적대적 AI 공격 기반 ISO 컨테이너 코드 인식 보안성 강화 솔루션의 구현**

**Implementation of a Security-Enchancement Solution for ISO 6346 Container Code Recognition against Adversarial AI Attacks**

The headings above follow the submitted PDF, including its English spelling. The proceedings entry uses “Security-Enhancement.”

Seon-Ah Kim, Mi-Ji Kim, So-Hyun Mun, Jae-Yeon Jeong, and Hyun-Joo An. *2025 Annual Conference of KIPS (ACK 2025)*, proceedings 32(2), pp. 872–873, November 2025. [Proceedings entry](https://kiss.kstudy.com/Detail/Ar?key=4210054) · [Conference program](https://di0zxmb8pwajl.cloudfront.net/kips/conference/ack2025/ACK_programbook_2025.pdf#page=36).

## Research Contributions

The paper evaluated a detection-and-recognition pipeline under controlled image changes. It reported recognition failures, perturbation, changed pixels, and runtime using a study-specific success definition.

## Methodology and Dataset

YOLOv4 detects a code region in each image. A CRNN uses convolutional and recurrent feature processing and CTC decoding to read the crop. The paper reports 31,161 front-view container images from crane capture locations and a random sample of 100 test images. The dataset was [AI Hub's 커넥티드 항만을 위한 물류 인프라 데이터](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523), led by Dongyang Systems. Original images, annotations and identifiers stay outside Git. [Input guide](data/README.md).

## Experimental Results

Published Table 1. The paper labels the first row **PGD**. Its setup section lists **FGSM** in the corresponding position.

| Method as printed | Success rate | Reported L2 | Mean modified pixels | Mean time (s) |
| --- | ---: | ---: | ---: | ---: |
| PGD | 95.00% | 326.64 | 858.88 | 5.45 |
| JSMA | 83.00% | 267.98 | 110.35 | 100.83 |
| Square | 52.00% | 401.00 | 798.38 | 45.34 |
| ZOO | 35.00% | 2,350.00 | 498,450.54 | 7,223.45 |

![Published success rates from Table 1](results/figures/paper_comparison.svg)

## Key Findings

The row labeled PGD had the highest reported success rate and shortest time. JSMA had the smallest reported mean modified-pixel count. The archived JSMA summary confirms 83% success and 110.35 mean modified pixels among successes, and reports a mean of 260.83 s per image across the run. The two runtime figures remain distinct. [Result provenance](results/README.md).

## Repository Structure

- `recognize.py` implements clean YOLOv4 detection, CRNN SavedModel inference and CTC decoding.
- `evaluation.py` reports exact match, character error rate and syntax rate for a labeled CSV.
- `results/` contains the published comparison, a chart and the separate legacy summary.
- `docs/`, `data/`, and `models/` document provenance and local inputs.

## Installation & Usage

Python 3.12 can run the CSV metrics and tests with the standard library. Local image recognition uses NumPy, OpenCV and TensorFlow.

```text
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python evaluation.py data/clean_predictions.csv
python recognize.py --help
```

See the [model guide](models/README.md) for the clean inference command. The CLI reads local files and prints aggregate metrics. Exact-match accuracy uses independent ground truth. The syntax rate checks the expected ISO 6346 text pattern.

## Implementation Notes & Limitations

The adapter was independently reconstructed from the project's clean-recognition report and published model descriptions. Original weights and preprocessing compatibility could not be checked. Source filenames show separate direct and ART PGD runners. Their settings and equivalence to the PGD row remain unverified. The published benchmark was not rerun. The repository describes an offline study, with no verification against a live terminal. [Methods and scope](docs/methodology.md).

## References

- Kim et al., ACK 2025, paper KIPS_C2025B0164. [Proceedings](https://kiss.kstudy.com/Detail/Ar?key=4210054).
- AI Hub, *커넥티드 항만을 위한 물류 인프라 데이터*. [Dataset documentation](https://aihub.or.kr/aihubdata/data/view.do?dataSetSn=523).
