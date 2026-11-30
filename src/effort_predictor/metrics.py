from __future__ import annotations

import math


def classification_metrics(truth: list[str], predictions: list[str], probabilities: list[dict], names: list[str]) -> dict:
    if not truth:
        return {"sample_count": 0, "metrics": None}
    rank = {v:i for i,v in enumerate(names)}
    matrix = [[0 for _ in names] for _ in names]
    for actual, predicted in zip(truth, predictions):
        matrix[rank[actual]][rank[predicted]] += 1
    recalls, f1s = {}, []
    for i, name in enumerate(names):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted_count = sum(row[i] for row in matrix)
        recalls[name] = tp / support if support else None
        denom = support + predicted_count
        if denom:
            f1s.append(2 * tp / denom)
    n = len(truth)
    distance = [abs(rank[a] - rank[p]) for a,p in zip(truth, predictions)]
    brier = sum(sum((prob.get(name, 0.0) - int(a == name)) ** 2 for name in names) for a,prob in zip(truth,probabilities)) / n
    return {"sample_count": n, "accuracy": sum(a == p for a,p in zip(truth,predictions)) / n,
            "macro_f1_observed_union": sum(f1s) / len(f1s), "per_class_recall": recalls,
            "mean_absolute_band_distance": sum(distance) / n,
            "within_one_band_accuracy": sum(d <= 1 for d in distance) / n,
            "severe_underestimate_rate_ge2": sum(rank[a] - rank[p] >= 2 for a,p in zip(truth,predictions)) / n,
            "multiclass_brier_sum": brier,
            "log_loss": -sum(math.log(max(prob.get(a,0),1e-15)) for a,prob in zip(truth,probabilities)) / n,
            "band_order": names, "confusion_matrix_true_rows": matrix,
            "probability_calibration": "not_calibrated"}
