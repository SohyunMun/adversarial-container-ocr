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
            axes[1].bar(x + (offset - .5) * width,
                        [np.nan if value is None else 100 * value for value in values],
                        width, label=label, color=color)
        axes[1].set_xticks(x, classes)
        axes[1].legend(frameon=False, fontsize=8)
    else:
        axes[1].text(.5, .5, _label("문자 정답 표본이 없습니다", "No OCR references", korean),
                     ha="center", va="center", transform=axes[1].transAxes)
        axes[1].set_xticks([])
    axes[1].set_title(_label("정답 범위별 CER", "CER by evaluation scope", korean))
    axes[1].set_ylabel(_label("문자 오류율 (%)", "Character error rate (%)", korean))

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
    axes[0].set_title(_label("학습·검증 CTC 손실", "Training and validation CTC loss", korean))
    axes[0].set_xlabel(_label("에폭", "Epoch", korean))
    axes[0].set_ylabel(_label("CTC 손실", "CTC loss", korean))
    axes[0].legend(frameon=False)
    axes[1].plot(epochs, [100 * value for value in report.get("validation_cer", [])],
                 marker="o", color="#d47a45")
    axes[1].set_title(_label("검증 CER", "Validation CER", korean))
    axes[1].set_xlabel(_label("에폭", "Epoch", korean))
    axes[1].set_ylabel(_label("문자 오류율 (%)", "Character error rate (%)", korean))
    return _save(fig, path)


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_robustness_results(paper_csv, timing_csv, path):
    """논문 보고 집계와 별도 실행 시간을 출처별로 표시합니다."""
    import math

    plt = _pyplot()
    paper = _read_csv(paper_csv)
    timings = _read_csv(timing_csv)
    if not paper:
        raise ValueError("논문 결과 CSV에 행이 필요합니다.")
    jsma_rows = [row for row in timings if row.get("method") == "JSMA"]
    if len(jsma_rows) != 1:
        raise ValueError("별도 시간 CSV에는 JSMA 행이 하나 있어야 합니다.")

    numeric_fields = ("success_rate_pct", "reported_mean_l2",
                      "reported_mean_modified_pixels", "mean_time_seconds")
    for row in paper:
        if not row.get("method"):
            raise ValueError("논문 결과의 method 값은 비어 있을 수 없습니다.")
        for field in numeric_fields:
            value = float(row[field])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"논문 결과의 {field} 값은 유한한 0 이상이어야 합니다.")
    paper_jsma = [row for row in paper if row["method"] == "JSMA"]
    if len(paper_jsma) != 1:
        raise ValueError("논문 결과 CSV에는 JSMA 행이 하나 있어야 합니다.")

    timing = jsma_rows[0]
    separate_fields = ("samples", "successes", "mean_time_seconds_all_images",
                       "mean_time_seconds_success_only_recomputed")
    if int(timing["samples"]) < 1 or int(timing["successes"]) < 0:
        raise ValueError("별도 JSMA 집계의 표본 수가 유효하지 않습니다.")
    times = [float(paper_jsma[0]["mean_time_seconds"]),
             float(timing["mean_time_seconds_all_images"]),
             float(timing["mean_time_seconds_success_only_recomputed"])]
    if any(not math.isfinite(value) or value < 0 for value in times):
        raise ValueError("JSMA 실행 시간은 유한한 0 이상이어야 합니다.")

    korean = _configure_font()
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.7), layout="constrained")
    fig.suptitle(_label("기존 논문 집계와 별도 JSMA 실행 기록",
                        "Published aggregates and separate JSMA run", korean))
    methods = [row["method"] for row in paper]
    panels = (
        ("success_rate_pct", _label("논문 표 성공률", "Published success rate", korean),
         _label("성공률 (%)", "Success rate (%)", korean), "#3976a8", False),
        ("reported_mean_l2", _label("논문 표 L2 보고값", "Reported L2 values", korean),
         _label("논문 보고값 · 단위 미확인", "Reported values · unit unspecified", korean), "#d47a45", False),
        ("reported_mean_modified_pixels", _label("변경 픽셀 관련 보고값", "Reported modified-pixel values", korean),
         _label("논문 보고값 · 로그 스케일", "Reported values · log scale", korean), "#55936d", True),
    )
    for axis, (field, title, ylabel, color, logarithmic) in zip(axes[:3], panels):
        values = [float(row[field]) for row in paper]
        bars = axis.bar(methods, values, color=color)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        if logarithmic:
            if any(value <= 0 for value in values):
                raise ValueError("로그 그래프의 변경 픽셀 보고값은 양수여야 합니다.")
            axis.set_yscale("log")
        elif field == "success_rate_pct":
            axis.set_ylim(0, 110)
        for bar, value in zip(bars, values):
            y = value * 1.08 if logarithmic else value + max(values) * .025
            axis.annotate(f"{value:,.2f}", (bar.get_x() + bar.get_width() / 2, y),
                          ha="center", va="bottom", fontsize=8)
        axis.grid(axis="y", alpha=.2)

    labels = [_label("논문 표", "Paper table", korean),
              _label(f"별도 전체 ({timing['samples']}장)",
                     f"Separate: all ({timing['samples']})", korean),
              _label(f"별도 성공 ({timing['successes']}장)",
                     f"Separate: successes ({timing['successes']})", korean)]
    bars = axes[3].bar(labels, times, color=("#3976a8", "#d47a45", "#b84d4d"))
    axes[3].set_title(_label("JSMA 평균 시간 · 출처별 집계", "JSMA mean time · separate sources", korean))
    axes[3].set_ylabel(_label("초", "Seconds", korean))
    axes[3].tick_params(axis="x", labelrotation=18)
    for bar, value in zip(bars, times):
        axes[3].annotate(f"{value:,.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                         xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    axes[3].grid(axis="y", alpha=.2)
    return _save(fig, path)
