"""Metrics for day bands. Matrix rows are actual bands and columns are predictions."""
from __future__ import annotations

from statistics import fmean


def classification_metrics(truth: list[str], predictions: list[str], bands: list[str]) -> dict:
    if not bands or len(set(bands)) != len(bands):
        raise ValueError("分类档位不能为空或重复。")
    if len(truth) != len(predictions):
        raise ValueError("真实标签与预测数量不一致。")
    positions = {band: i for i, band in enumerate(bands)}
    matrix = [[0] * len(bands) for _ in bands]
    for actual, predicted in zip(truth, predictions):
        if actual not in positions or predicted not in positions:
            raise ValueError("分类结果中包含未知档位。")
        matrix[positions[actual]][positions[predicted]] += 1

    per_class = {}
    for i, band in enumerate(bands):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        per_class[band] = {
            "support": support,
            "predicted": predicted,
            "precision": tp / predicted if predicted else 0.0,
            "recall": tp / support if support else 0.0,
            "f1": 2 * tp / (support + predicted) if support + predicted else 0.0,
        }

    # The primary macro uses sklearn's usual union of actual and predicted labels.
    # Also report a common denominator when comparing folds with missing bands.
    observed = [name for name, c in per_class.items() if c["support"] or c["predicted"]]

    def macro(names):
        return {f"macro_{metric}": fmean(per_class[b][metric] for b in names) if truth else None
                for metric in ("precision", "recall", "f1")}

    return {
        "sample_count": len(truth),
        "band_order": bands,
        "confusion_matrix_true_rows": matrix,
        "zero_division": 0,
        "per_class": per_class if truth else None,
        "macro_bands": observed,
        **macro(observed),
        "all_bands": macro(bands),
    }
