"""Check evidence, voting, and evaluation without invoking a model."""
import json
from pathlib import Path
import unittest

from effort_predictor.extraction_metrics import score_extraction, score_retrieval
from effort_predictor.nesma import candidate_ledger
from effort_predictor.research_pipeline import (
    _consensus, _merge, decode, describe_feature_schema, feature_values, prepare,
    retrieval_query, validate_feature_values,
)


class ResearchPipelineTests(unittest.TestCase):
    def test_short_retrieval_query_preserves_full_prepared_part(self):
        part = {"title": "标题", "blocks": [{"text": f"区块{i}"} for i in range(1, 10)]}
        query = retrieval_query(part)
        self.assertEqual(query, "标题\n区块1 区块2 区块3 区块4 区块5 区块6")
        self.assertEqual(len(part["blocks"]), 9)

    def test_evidence_and_fp(self):
        item = {"owner": "个贷系统", "kind": "查询", "action": "新增", "object": "查询",
                "ref": "B1", "quote": "新增查询", "fp": "EQ", "peer": None}
        blocks = [{"block_id": "B1", "text": item["quote"]}]
        result = decode(json.dumps({"items": [item]}), blocks)
        self.assertEqual(result[0]["owner"], "个人信贷系统")
        self.assertEqual(feature_values(_merge(result * 2))["fx_candidate_fp"], 4)
        spaced = {**item, "kind": " 查询 ", "action": " 新增 ", "fp": " EQ"}
        self.assertEqual(decode(json.dumps({"items": [spaced]}), blocks), result)
        with self.assertRaisesRegex(ValueError, "逐字定位"):
            decode(json.dumps({"items": [{**item, "ref": "RAG-1"}]}), blocks)
        with self.assertRaisesRegex(ValueError, "对象名称"):
            decode(json.dumps({"items": [{**item, "object": "其他对象"}]}), blocks)
        no_peer = {key: value for key, value in item.items() if key != "peer"}
        self.assertIsNone(decode(json.dumps({"items": [no_peer]}), blocks)[0]["peer"])
        self.assertEqual(_consensus([result, result], 5), [])
        disagree = [{**result[0], "fp": None}]
        self.assertEqual(_consensus([result, result, disagree], 5)[0]["fp"], None)

    def test_nesma_candidate_ledger_deduplicates_and_holds_conflicts(self):
        item = {"owner": "个人信贷系统", "kind": "查询", "action": "调整",
                "object": "业务查询", "ref": "B1", "fp": "EQ", "peer": None}
        second = {**item, "object": "业务 查询", "ref": "B2"}
        ledger = candidate_ledger([item, second])
        self.assertEqual(ledger["counts"]["EQ"], 1)
        self.assertEqual(ledger["candidates"][0]["refs"], ["B1", "B2"])
        conflict = candidate_ledger([item, {**second, "fp": "EO"}])
        self.assertEqual(conflict["weighted_total"], 0)
        self.assertEqual(conflict["candidates"][0]["reasons"], ["conflicting_fp_types"])
        unknown = {**item, "owner": "未明确", "kind": "集成", "peer": "未明确"}
        self.assertEqual(candidate_ledger([unknown])["weighted_total"], 0)
        self.assertEqual(feature_values([unknown])["fx_external_peer_count"], 0)

    def test_metrics_include_missing_requirements(self):
        item = {"owner": "未明确", "kind": "配置", "action": "调整", "object": "项",
                "ref": "B1", "quote": "配置", "peer": None, "fp": None}
        refs = [{"request_id": key, "review_status": "verified", "items": [item]} for key in ("A", "B")]
        report = score_extraction([{"request_id": "A", "complete": True, "items": [item]}], refs)
        self.assertEqual(report["valid_rate"], 0.5)
        self.assertEqual(report["micro"]["work_items"]["recall"], 0.5)
        self.assertAlmostEqual(report["micro"]["work_items"]["f1"], 2 / 3)
        retrieval = score_retrieval([{"review_status": "verified", "relevant": ["B", "C"], "retrieved": ["A", "B"]}])
        self.assertEqual((retrieval["recall_at_k"], retrieval["mrr_at_k"]), (0.5, 0.5))

    def test_contract_and_missing_counts(self):
        features = feature_values([])
        self.assertEqual(len(features), 24)
        self.assertEqual(list(features), describe_feature_schema()["columns"])
        self.assertEqual(set(features.values()), {0})
        with self.assertRaises(ValueError):
            validate_feature_values({})
        with self.assertRaisesRegex(ValueError, "工作项总数"):
            validate_feature_values({**features, "fx_work_count": 1})
        with self.assertRaisesRegex(ValueError, "加权分"):
            validate_feature_values({**features, "fx_eq": 1})
        report = score_extraction([], [{
            "request_id": "A", "review_status": "verified", "items": [], "features": {"fx_work_count": 0},
        }])
        self.assertEqual(report["count_mae"]["fx_work_count"],
                         {"mae": None, "evaluated": 0, "annotated": 1})

    def test_no_answer_retrieval(self):
        report = score_retrieval([
            {"review_status": "verified", "relevant": [], "retrieved": ["A"]},
            {"review_status": "verified", "relevant": [], "retrieved": []},
        ])
        self.assertEqual(report["no_answer_false_context_rate"], 0.5)
        self.assertIsNone(report["recall_at_k"])

    def test_existing_loan_scope_isolation(self):
        folder = Path(__file__).resolve().parents[1] / "data/documents"
        if not (folder / "REQ-006.docx").exists():
            self.skipTest("Approved local document directory required")
        mixed, _, _, _ = prepare(folder / "REQ-006.docx")
        self.assertTrue(any(p["loan"] for p in mixed))
        self.assertTrue(any(not p["loan"] for p in mixed))
        no_loan, _, _, _ = prepare(folder / "REQ-005.docx")
        self.assertFalse(any(p["loan"] for p in no_loan))
