"""Evaluate extraction and retrieval against independently reviewed answers."""
from collections import Counter
from statistics import mean

from .nesma import candidate_ledger
from .research_pipeline import item_key


def _report(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {"precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            "true_positive": tp, "false_positive": fp, "false_negative": fn}


def _pairs(rows, gold):
    def index(values, *, allow_empty=False):
        result = {r["request_id"]: r for r in values}
        if (not result and not allow_empty) or len(result) != len(values) or "" in result:
            raise ValueError("需要唯一且非空的需求编号。")
        return result
    results, reference = index(rows, allow_empty=True), index(gold)
    if set(results) - set(reference):
        raise ValueError("实验结果含未纳入复核的问题。")
    if any(r.get("review_status") != "verified" for r in reference.values()):
        raise ValueError("抽取评估只接收已复核的标注。")
    return [(results.get(k), g) for k, g in reference.items()]


def score_extraction(results, gold):
    pairs = _pairs(results, gold)
    def work(items):
        return {item_key(i) for i in items}
    def candidates(items):
        return {(row["owner"], row["object_key"], row["types"][0])
                for row in candidate_ledger(items)["candidates"] if row["status"] == "candidate"}
    selectors = {
        "work_items": work,
        "nesma_candidates": candidates,
        "evidence_location": lambda items: {(item_key(i), i["ref"]) for i in items},
        "direct_systems": lambda items: {i["owner"] for i in items if i["owner"] != "未明确"},
    }
    totals = {k: Counter() for k in selectors}
    errors = {}
    targets = Counter()
    evaluations = []
    for output, expected in pairs:
        valid = bool(output and output.get("complete") is True)
        items = output["items"] if valid else []
        for name, select in selectors.items():
            result, reference = select(items), select(expected["items"])
            totals[name].update(tp=len(result & reference), fp=len(result - reference),
                                fn=len(reference - result))
        for feature, target in expected.get("features", {}).items():
            if not feature.startswith("fx_") or type(target) not in (int, float):
                continue
            targets[feature] += 1
            available = output.get("features", {}).get(feature) if valid else None
            if type(available) in (float, int):
                errors.setdefault(feature, []).append(abs(available - target))
        exact = valid and work(items) == work(expected["items"])
        evaluations.append({"request_id": expected["request_id"], "valid": valid, "exact_item_set": exact})
    count = sum(r["valid"] for r in evaluations)
    return {"requests": len(pairs), "valid_requests": count, "valid_rate": count / len(pairs),
            "exact_item_set_rate": mean(r["exact_item_set"] for r in evaluations),
            "micro": {k: _report(**totals[k]) for k in selectors},
            "count_mae": {k: {"mae": mean(errors[k]) if k in errors else None,
                             "evaluated": len(errors.get(k, ())), "annotated": n}
                          for k, n in targets.items()},
            "per_request": evaluations}


def score_retrieval(rows):
    if not rows or any(row.get("review_status") != "verified" for row in rows):
        raise ValueError("需要已复核的检索标注。")
    scores = []
    no_answer = []
    for row in rows:
        relevant, retrieved = row["relevant"], row["retrieved"]
        for ids in (relevant, retrieved):
            if (not isinstance(ids, list) or not all(isinstance(i, str) and i.strip() for i in ids)
                    or len(ids) != len(set(ids))):
                raise ValueError("相关片段和检索结果需由不重复的非空片段 ID 组成。")
        if not relevant:
            no_answer.append(bool(retrieved))
            continue
        relevant = set(relevant)
        ranks = [rank for rank, key in enumerate(retrieved, 1) if key in relevant]
        scores.append((len(ranks) / len(relevant), bool(ranks), 1 / ranks[0] if ranks else 0.0))
    recall, hit, rr = zip(*scores) if scores else ((), (), ())
    return {"queries": len(rows), "answerable_queries": len(scores),
            "no_answer_queries": len(no_answer),
            "recall_at_k": mean(recall) if recall else None,
            "hit_at_k": mean(hit) if hit else None, "mrr_at_k": mean(rr) if rr else None,
            "no_answer_false_context_rate": mean(no_answer) if no_answer else None}
