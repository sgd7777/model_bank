"""Group provisional function-point candidates from validated requirement items."""
from collections import Counter
import re
import unicodedata


# Early estimated FPA uses low data-function and average transaction weights.
FP_WEIGHTS = {"ILF": 7, "EIF": 5, "EI": 4, "EO": 5, "EQ": 4}
DATA_FUNCTIONS = {"ILF", "EIF"}
UNKNOWN_SYSTEM = "未明确"


def _object_key(value):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value).casefold())


def candidate_ledger(items):
    """Keep the evidence and leave ambiguous types and actions for review.

    The object name is a reproducible grouping key. A reviewer still needs to
    confirm the application boundary, logical data group or elementary process.
    """
    groups = {}
    for item in items:
        fp = item.get("fp")
        if fp not in FP_WEIGHTS or item["kind"] == "物理表":
            continue
        family = "data_function" if fp in DATA_FUNCTIONS else "transaction"
        key = (item["owner"], _object_key(item["object"]), family)
        groups.setdefault(key, []).append(item)

    candidates, counts = [], Counter()
    for key, group in sorted(groups.items()):
        owner, object_key, family = key
        types = sorted({item["fp"] for item in group})
        actions = sorted({item["action"] for item in group})
        reasons = []
        if owner == UNKNOWN_SYSTEM:
            reasons.append("boundary_unspecified")
        if len(types) > 1:
            reasons.append("conflicting_fp_types")
        if len(actions) > 1:
            reasons.append("conflicting_change_actions")
        weight = 0
        if not reasons:
            counts[types[0]] += 1
            weight = FP_WEIGHTS[types[0]]
        candidates.append({
            "owner": owner,
            "object": group[0]["object"],
            "object_key": object_key,
            "family": family,
            "types": types,
            "actions": actions,
            "refs": sorted({item["ref"] for item in group}),
            "status": "needs_review" if reasons else "candidate",
            "reasons": reasons,
            "estimated_weight": weight,
        })
    return {
        "method": "estimated_fpa_candidate",
        "candidates": candidates,
        "counts": {fp: counts[fp] for fp in FP_WEIGHTS},
        "weighted_total": sum(FP_WEIGHTS[fp] * n for fp, n in counts.items()),
    }
