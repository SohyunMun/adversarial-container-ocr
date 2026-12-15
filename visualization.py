"""데이터 검증과 OCR 평가 집계를 한국어 그래프로 표시합니다."""

import csv
from pathlib import Path


DATA_KIND_LABELS = {
    "approved_local_data": "승인된 로컬 데이터",
    "synthetic_text_images": "합성 문자 영상",
    "synthetic_boxes_and_strings": "합성 박스와 문자열",
    "paper_aggregate_results": "논문 집계 결과",
}


def _configure_font():
    import matplotlib
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    candidates = ("Malgun Gothic", "Noto Sans CJK KR", "Noto Sans KR", "AppleGothic")
    selected = next((name for name in candidates if name in installed), None)
    matplotlib.rcParams["font.family"] = selected or "DejaVu Sans"
    matplotlib.rcParams["axes.unicode_minus"] = False
    return selected is not None


def _pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _label(korean, english, korean_font):
    return korean if korean_font else english


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def plot_ocr_report(report, path):
    """평가 JSON의 실제 검출·OCR 집계를 한 그림으로 표시합니다."""
    import numpy as np

    plt = _pyplot()
    korean = _configure_font()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    kind = report.get("data_kind", "")
    dataset = DATA_KIND_LABELS.get(kind, "평가 데이터")
    fig.suptitle(_label(f"{dataset} 단계별 OCR 평가", "Staged OCR evaluation", korean), fontsize=14)

    detection = report.get("detection", {}).get("by_class", {})
    classes = list(detection)
    metrics = ("precision", "recall", "f1")
    metric_names = [_label("정밀도", "Precision", korean),
                    _label("재현율", "Recall", korean), "F1"]
    if classes:
        x = np.arange(len(classes))
        width = 0.24
        for index, metric in enumerate(metrics):
            values = [detection[name].get(metric) for name in classes]
            values = [0 if value is None else value for value in values]
            axes[0].bar(x + (index - 1) * width, values, width, label=metric_names[index])
        axes[0].set_xticks(x, classes)
        axes[0].set_ylim(0, 1.05)
        axes[0].legend(frameon=False, fontsize=8)
    else:
        axes[0].text(.5, .5, _label("검출 정답 라벨이 없습니다", "No detection labels", korean),
                     ha="center", va="center", transform=axes[0].transAxes)
        axes[0].set_xticks([])
    axes[0].set_title(_label("클래스별 검출 성능", "Detection by class", korean))
    axes[0].set_ylabel(_label("점수", "Score", korean))

    matched = report.get("recognition_matched", {})
    end_to_end = report.get("recognition", {})
    classes = list(dict.fromkeys([*matched, *end_to_end]))
    if classes:
        x = np.arange(len(classes))
        width = .34
        for offset, (source, label, color) in enumerate((
            (matched, _label("매칭 정답", "Matched only", korean), "#3976a8"),
            (end_to_end, _label("전체 정답", "All ground truth", korean), "#d47a45"),
        )):
            values = [source.get(name, {}).get("character_error_rate") for name in classes]
            axes[1].bar(x + (offset - .5) * width, [np.nan if v is None else v for v in values],
                        width, label=label, color=color)
        axes[1].set_xticks(x, classes)
        axes[1].legend(frameon=False, fontsize=8)
    else:
        axes[1].text(.5, .5, _label("문자 정답 표본이 없습니다", "No OCR references", korean),
                     ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_xticks([])
    axes[1].set_title(_label("정답 범위별 CER", "CER by evaluation scope", korean))
    axes[1].set_ylabel("CER")

    operations = ("insertions", "deletions", "substitutions")
    operation_names = [_label("삽입", "Insertion", korean),
                       _label("삭제", "Deletion", korean),
                       _label("치환", "Substitution", korean)]
    if classes:
        x = np.arange(len(operations))
        width = .8 / max(1, len(classes))
        for index, kind in enumerate(classes):
            stats = end_to_end.get(kind, {})
            values = [stats.get(operation, 0) or 0 for operation in operations]
            axes[2].bar(x - .4 + width / 2 + index * width, values, width, label=kind)
        axes[2].set_xticks(x, operation_names)
        axes[2].legend(frameon=False, fontsize=8)
    else:
        axes[2].text(.5, .5, _label("문자 오류가 없습니다", "No character errors", korean),
                     ha="center", va="center", transform=axes[2].transAxes)
        axes[2].set_xticks([])
    axes[2].set_title(_label("전체 정답 기준 편집 오류", "Edit operations", korean))
    axes[2].set_ylabel(_label("오류 수", "Count", korean))
    return _save(fig, path)


def plot_dataset_report(report, path):
    """검증 보고서의 이미지 크기와 유효 클래스별 영역 수를 표시합니다."""
    plt = _pyplot()
    korean = _configure_font()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    sizes = report.get("image_dimensions", [])
    labels = [f"{item['width']}×{item['height']}" for item in sizes]
    axes[0].bar(labels, [item["images"] for item in sizes], color="#3976a8")
    axes[0].set_title(_label("이미지 크기별 표본 수", "Images by dimensions", korean))
    axes[0].set_ylabel(_label("이미지 수", "Images", korean))
    classes = report.get("class_summary", {})
    axes[1].bar(list(classes), [item["regions"] for item in classes.values()], color="#55936d")
    axes[1].set_title(_label("검증된 클래스별 영역 수", "Valid regions by class", korean))
    axes[1].set_ylabel(_label("영역 수", "Regions", korean))
    return _save(fig, path)


def plot_training_history(report, path):
    """합성 단어 학습의 실행된 loss와 Validation CER를 표시합니다."""
    import numpy as np

    plt = _pyplot()
    korean = _configure_font()
    epochs = np.arange(1, len(report.get("training_loss", [])) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    axes[0].plot(epochs, report.get("training_loss", []), marker="o",
                  label=_label("학습", "Training", korean))
    axes[0].plot(epochs, report.get("validation_loss", []), marker="o",
                  label=_label("검증", "Validation", korean))
    axes[0].set_title(_label("학습 및 검증 CTC Loss", "Training and validation CTC loss", korean))
    axes[0].set_xlabel(_label("에폭", "Epoch", korean))
    axes[0].set_ylabel("Loss")
    axes[0].legend(frameon=False)
    axes[1].plot(epochs, report.get("validation_cer", []), marker="o", color="#d47a45")
    axes[1].set_title(_label("검증 CER", "Validation CER", korean))
    axes[1].set_xlabel(_label("에폭", "Epoch", korean))
    axes[1].set_ylabel("CER")
    return _save(fig, path)


def plot_scale_comparison(rows, path):
    """실제로 완료된 합성 문자 영상 학습 규모의 Test 집계를 비교합니다."""
    import math

    rows = list(rows)
    required = ("train_samples", "test_cer", "test_exact_match_rate", "training_seconds")
    if not rows:
        raise ValueError("완료된 학습 실험 집계가 하나 이상 필요합니다.")
    for row in rows:
        if any(row.get(key) is None for key in required):
            raise ValueError("규모 비교에는 학습 표본 수, Test CER, Exact Match Rate, 학습 시간이 필요합니다.")
        if (type(row["train_samples"]) is not int or row["train_samples"] < 1
                or any(not math.isfinite(float(row[key])) for key in required[1:])
                or float(row["test_cer"]) < 0
                or not 0 <= float(row["test_exact_match_rate"]) <= 1
                or float(row["training_seconds"]) < 0):
            raise ValueError("규모 비교 집계에 유효하지 않은 값이 있습니다.")

    plt = _pyplot()
    korean = _configure_font()
    rows.sort(key=lambda row: (row["train_samples"], row.get("started_at_utc", "")))
    samples = [row["train_samples"] for row in rows]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained")
    fig.suptitle(_label("일반 OCR 합성 학습 규모별 Test 비교", "Synthetic OCR test metrics by training-set size", korean))
    series = (
        ("test_cer", _label("Test CER", "Test CER", korean), "#d47a45"),
        ("test_exact_match_rate", _label("Test Exact Match Rate", "Test exact-match rate", korean), "#3976a8"),
        ("training_seconds", _label("학습 시간 (초)", "Training time (seconds)", korean), "#55936d"),
    )
    for axis, (key, label, color) in zip(axes, series):
        axis.plot(samples, [float(row[key]) for row in rows], marker="o", color=color)
        axis.set_xlabel(_label("Train 표본 수", "Training samples", korean))
        axis.set_ylabel(label)
        axis.set_xticks(samples)
        axis.tick_params(axis="x", labelrotation=20)
        axis.grid(axis="y", alpha=.25)
    return _save(fig, path)


def plot_scale_training_summary(rows, path):
    """Plot completed GPU scale metrics using public aggregate rows."""
    import math

    rows = sorted(list(rows), key=lambda row: int(row["train_samples"]))
    required = ("train_samples", "validation_cer", "test_cer", "test_exact_match_rate",
                "training_seconds", "total_training_steps")
    if not rows or any(any(row.get(key) is None for key in required) for row in rows):
        raise ValueError("Completed scale rows must include validation, test, runtime, and step metrics.")
    for row in rows:
        if any(not math.isfinite(float(row[key])) for key in required):
            raise ValueError("Scale summary contains a non-finite metric.")

    plt = _pyplot()
    korean = _configure_font()
    samples = [int(row["train_samples"]) for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    fig.suptitle(_label("일반 OCR 합성 학습 규모 비교", "Synthetic OCR training scale comparison", korean))

    axes[0, 0].plot(samples, [float(row["validation_cer"]) for row in rows],
                    marker="o", label=_label("검증 CER", "Validation CER", korean))
    axes[0, 0].plot(samples, [float(row["test_cer"]) for row in rows],
                    marker="s", label=_label("Test CER", "Test CER", korean))
    axes[0, 0].set_xlabel(_label("Train 표본 수", "Training samples", korean))
    axes[0, 0].set_ylabel("CER")
    axes[0, 0].legend()
    axes[0, 0].grid(axis="y", alpha=.25)

    axes[0, 1].plot(samples, [float(row["test_exact_match_rate"]) for row in rows],
                    marker="o", color="#3976a8")
    axes[0, 1].set_xlabel(_label("Train 표본 수", "Training samples", korean))
    axes[0, 1].set_ylabel(_label("Test 완전 일치율", "Test exact-match rate", korean))
    axes[0, 1].grid(axis="y", alpha=.25)

    axes[1, 0].plot(samples, [float(row["training_seconds"]) for row in rows],
                    marker="o", color="#55936d")
    axes[1, 0].set_xlabel(_label("Train 표본 수", "Training samples", korean))
    axes[1, 0].set_ylabel(_label("학습 시간 (초)", "Training time (seconds)", korean))
    axes[1, 0].grid(axis="y", alpha=.25)

    axes[1, 1].plot(samples, [int(row["total_training_steps"]) for row in rows],
                    marker="o", color="#d47a45")
    axes[1, 1].set_xlabel(_label("Train 표본 수", "Training samples", korean))
    axes[1, 1].set_ylabel(_label("전체 학습 Step", "Total training steps", korean))
    axes[1, 1].grid(axis="y", alpha=.25)
    for axis in axes.flat:
        axis.set_xticks(samples)
    return _save(fig, path)


def plot_scale_history(rows, path):
    """Plot per-epoch training and validation loss for completed scale runs."""
    rows = list(rows)
    if not rows:
        raise ValueError("Completed scale history rows are required.")
    plt = _pyplot()
    korean = _configure_font()
    sizes = sorted({int(row["train_samples"]) for row in rows})
    colors = {size: plt.get_cmap("tab10")(index) for index, size in enumerate(sizes)}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle(_label("학습 규모별 Loss", "Loss by training scale", korean))
    for size in sizes:
        selected = sorted((row for row in rows if int(row["train_samples"]) == size),
                          key=lambda row: int(row["epoch"]))
        epochs = [int(row["epoch"]) for row in selected]
        color = colors[size]
        axes[0].plot(epochs, [float(row["training_loss"]) for row in selected],
                     marker="o", color=color, label=f"{size:,}")
        axes[1].plot(epochs, [float(row["validation_loss"]) for row in selected],
                     marker="o", color=color, label=f"{size:,}")
    axes[0].set_title(_label("학습 Loss", "Training loss", korean))
    axes[1].set_title(_label("검증 Loss", "Validation loss", korean))
    for axis in axes:
        axis.set_xlabel(_label("Epoch", "Epoch", korean))
        axis.set_ylabel("Loss")
        axis.grid(alpha=.25)
        axis.legend(title=_label("Train 표본", "Training samples", korean))
    return _save(fig, path)


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_robustness_results(paper_csv, timing_csv, path):
    """논문 표와 별도 JSMA 실행 집계를 구분해 그립니다."""
    import numpy as np

    plt = _pyplot()
    paper = _read_csv(paper_csv)
    timings = _read_csv(timing_csv)
    if not paper or not timings:
        raise ValueError("논문 결과와 별도 시간 집계 CSV에 행이 필요합니다.")
    korean = _configure_font()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    fig.suptitle(_label("기존 논문 표와 별도 실행의 집계", "Published and separate-run aggregates", korean))
    methods = [row["method"] for row in paper]
    success = [float(row["success_rate_pct"]) for row in paper]
    axes[0].bar(methods, success, color="#3976a8")
    axes[0].set_ylim(0, 100)
    axes[0].set_title(_label("논문 표의 공격 성공률", "Success rate in paper table", korean))
    axes[0].set_ylabel(_label("성공률 (%)", "Success rate (%)", korean))
    modified = [float(row["reported_mean_modified_pixels"]) for row in paper]
    axes[1].bar(methods, modified, color="#55936d")
    axes[1].set_yscale("log")
    axes[1].set_title(_label("논문 표의 변경 픽셀 보고값", "Reported modified-pixel values", korean))
    axes[1].set_ylabel(_label("로그 스케일 · 논문 보고값", "Log scale · reported values", korean))
    jsma = next((row for row in timings if row["method"] == "JSMA"), None)
    paper_jsma = next(row for row in paper if row["method"] == "JSMA")
    if jsma is None:
        raise ValueError("별도 실행 집계에 JSMA 행이 없습니다.")
    labels = [_label("논문 표", "Paper table", korean),
              _label("별도 실행 전체 표본", "Separate run: all", korean),
              _label("별도 실행 성공 표본", "Separate run: successes", korean)]
    values = [float(paper_jsma["mean_time_seconds"]),
              float(jsma["mean_time_seconds_all_images"]),
              float(jsma["mean_time_seconds_success_only_recomputed"])]
    axes[2].bar(labels, values, color=("#3976a8", "#d47a45", "#b84d4d"))
    axes[2].tick_params(axis="x", labelrotation=18)
    axes[2].set_title(_label("JSMA 평균 실행 시간", "JSMA mean runtime", korean))
    axes[2].set_ylabel(_label("초", "Seconds", korean))
    return _save(fig, path)
