"""Behavioral and leakage checks; synthetic learner data is test-only and temporary."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / "src"))
from effort_predictor.common import load_config, read_json
from effort_predictor.dataset import split_temporal, check_disjoint, validate_training_rows
from effort_predictor.extraction import LocalQwenExtractor
from effort_predictor.features import aggregate, learner_row, FEATURE_NAMES
from effort_predictor.grading import band_for_hours, band_range, demo_grade
from effort_predictor.metrics import classification_metrics
from effort_predictor.parsing import parse_docx
from effort_predictor.pipeline import analyze_document, predict_document
from effort_predictor.sanitization import sanitize_document
from effort_predictor.validation import validate_ir

SAMPLE = ROOT / "pipeline/data/reference/银行业务需求说明书_姓名脱敏版.docx"


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SAMPLE.is_file():raise unittest.SkipTest('银行原件未包含在代码迁移包中；本地样例检查需授权原件。')
        cls.cfg = load_config()
        cls.analysis = analyze_document(SAMPLE,"TEST","unknown",cls.cfg)

    def test_actual_sample_scope_and_unknown_interface(self):
        a = self.analysis
        self.assertEqual((len(a["requirement"]["changes"]),len(a["requirement"]["business_rules"])),(5,6))
        self.assertEqual(a["features"]["products_count"],4)
        self.assertEqual(a["features"]["data_paths_count_observed"],1)
        self.assertEqual(a["features"]["systems_mentioned_count"],3)
        self.assertIsNone(a["features"]["technical_interface_count"])
        self.assertEqual(a["features"]["historical_backfill_state"],"absent")
        self.assertEqual(a["features"]["tests_explicit_state"],"unknown")

    def test_only_fixed_feature_columns(self):
        values = self.analysis["features"]
        self.assertEqual(tuple(values),FEATURE_NAMES)
        self.assertEqual(learner_row(values)["technical_interface_count"],-1)
        self.assertNotIn("source_sha256",values)
        self.assertNotIn("suggested_test_count",values)

    def test_all_evidence_is_exact_source_text(self):
        a = self.analysis
        blocks = {b["block_id"]:b for b in a["document"]["blocks"]}
        for e in a["requirement"]["evidence"]:
            self.assertIn(e["text"],blocks[e["block_id"]]["text"])

    def test_document_manifest_and_labels_are_separate(self):
        from effort_predictor.dataset import load_manifest
        no_labels = load_manifest(ROOT / "data/manifests/demo.csv")[0]
        labeled = load_manifest(ROOT / "data/manifests/demo.csv", ROOT / "data/labels/demo_historical_estimate.csv")[0]
        self.assertIsNone(no_labels["development_hours"])
        self.assertEqual(labeled["development_hours"],24)
        self.assertEqual(labeled["testing_hours"],12)
        self.assertEqual(labeled["label_quality"],"pending")
        self.assertEqual(labeled["estimation_as_of"],"")

    def test_trained_pipeline_keeps_output_contract(self):
        from types import SimpleNamespace
        p = {"band":"S","range":band_range("S",self.cfg),"probabilities":{"S":1.0},"unseen_training_classes":[]}
        model = SimpleNamespace(predict=lambda *args: {"status":"trained_requires_review","development":p,"testing":p,
                                                      "needs_human_review":True,"probability_calibration":"not_calibrated"})
        with tempfile.TemporaryDirectory() as tmp:
            result = predict_document(SAMPLE,"TEST","unknown",self.cfg,Path(tmp),model=model)
            self.assertEqual(result["learned_model"]["development_prediction"]["band"],"S")
            self.assertEqual(result["learned_model"]["class_probabilities"]["development"],{"S":1.0})
            self.assertIsNone(result["heuristic_demo"])

    def test_boolean_state_and_value_must_agree(self):
        ir = copy.deepcopy(self.analysis["requirement"])
        ir["facts"]["state_change"]["value"] = False
        with self.assertRaisesRegex(ValueError,"不一致"):
            validate_ir(ir,self.analysis["document"])

    def test_workload_answers_never_reach_extractor(self):
        content = json.dumps(self.analysis["document"]["blocks"],ensure_ascii=False)
        self.assertNotIn("开发预计工作量",content)
        self.assertNotIn("测试预计工作量",content)
        self.assertNotIn("1.5 人天",content)
        self.assertNotIn("24",json.dumps(self.analysis["redaction_audit"],ensure_ascii=False))

    def test_changing_history_answers_does_not_change_features_or_grade(self):
        with tempfile.TemporaryDirectory() as tmp:
            altered = Path(tmp) / "altered.docx"
            with ZipFile(SAMPLE) as source, ZipFile(altered,"w") as dest:
                for item in source.infolist():
                    data = source.read(item.filename)
                    if item.filename == "word/document.xml":
                        # Replace even when Word splits the original values into runs.
                        root = ET.fromstring(data)
                        ns = {"w":"http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
                        for p in root.findall(".//w:p",ns):
                            text = "".join(n.text or "" for n in p.findall(".//w:t",ns))
                            if "预计工作量" in text:
                                for n in p.findall(".//w:t",ns):
                                    if n.text:
                                        n.text = n.text.replace("1.5","999").replace("3","777")
                        data = ET.tostring(root,encoding="utf-8",xml_declaration=True)
                    dest.writestr(item,data)
            a = analyze_document(altered,"TEST","unknown",self.cfg)
            self.assertNotEqual(a["document"]["source_sha256"],self.analysis["document"]["source_sha256"])
            self.assertEqual(a["content_fingerprint"],self.analysis["content_fingerprint"])
            self.assertEqual(a["features"],self.analysis["features"])
            self.assertEqual(demo_grade(a["features"],self.cfg),demo_grade(self.analysis["features"],self.cfg))

    def test_invented_evidence_rejected(self):
        ir = copy.deepcopy(self.analysis["requirement"])
        ir["evidence"][0]["text"] = "不存在的虚构原文"
        with self.assertRaisesRegex(ValueError,"逐字"):
            validate_ir(ir,self.analysis["document"])

    def test_unknown_cannot_be_zero(self):
        ir = copy.deepcopy(self.analysis["requirement"])
        ir["facts"]["technical_interface_count"]["value"] = 0
        with self.assertRaisesRegex(ValueError,"null"):
            validate_ir(ir,self.analysis["document"])

    def test_target_field_rejected_by_schema(self):
        ir = copy.deepcopy(self.analysis["requirement"])
        ir["development_hours"] = 24
        with self.assertRaisesRegex(ValueError,"Schema"):
            validate_ir(ir,self.analysis["document"])

    def test_target_text_in_change_rejected(self):
        ir = copy.deepcopy(self.analysis["requirement"])
        ir["changes"][0]["description"] = "开发工作量24人时"
        with self.assertRaisesRegex(ValueError,"目标标签"):
            validate_ir(ir,self.analysis["document"])

    def test_conflict_and_missing_source_are_visible(self):
        ir = self.analysis["requirement"]
        self.assertEqual(ir["conflicts"][0]["state"],"conflict")
        self.assertIn("implementation_sections_missing",ir["review_flags"])
        self.assertIn("redacted_figure_unavailable",ir["review_flags"])

    def test_suggested_test_granularity_does_not_change_features(self):
        ir = copy.deepcopy(self.analysis["requirement"])
        ir["tests_proposed"] *= 3
        ir["unknowns"] += ["增加一个人工问题"]
        self.assertEqual(aggregate(ir),self.analysis["features"])

    def test_band_boundaries_and_missing(self):
        for hours, expected in ((None,None),(0,"ZERO"),(8,"XS"),(8.001,"S"),(24,"S"),(24.001,"M"),(40,"M"),(80,"L"),(80.1,"XL")):
            self.assertEqual(band_for_hours(hours,self.cfg),expected)
        self.assertIsNone(band_range("XL",self.cfg)["upper_person_days"])
        for invalid in (-1,float("nan"),float("inf"),True):
            with self.assertRaises(ValueError):
                band_for_hours(invalid,self.cfg)

    def test_demo_is_offline_and_not_a_trained_prediction(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(socket,"create_connection",side_effect=AssertionError("network forbidden")):
            result = predict_document(SAMPLE,"TEST","unknown",self.cfg,Path(tmp))
            self.assertEqual(result["learned_model"]["status"],"not_trained")
            self.assertIsNone(result["learned_model"]["development_prediction"])
            self.assertIsNone(result["heuristic_demo"]["class_probabilities"])
            self.assertEqual(result["heuristic_demo"]["development"]["band"],"M")
            self.assertEqual(result["heuristic_demo"]["testing"]["band"],"S")
            self.assertFalse(read_json(Path(tmp) / "run_manifest.json")["read_historical_label_file"])

    def test_missing_qwen_is_actionable_and_does_not_download(self):
        cfg = copy.deepcopy(self.cfg)
        with tempfile.TemporaryDirectory() as tmp:
            cfg["llm"]["local_model_path"] = tmp
            with patch.object(socket,"create_connection",side_effect=AssertionError("network forbidden")):
                with self.assertRaisesRegex(ValueError,"不会自动下载"):
                    LocalQwenExtractor().extract(self.analysis["document"],"TEST","unknown",cfg)

    def test_unknown_document_does_not_inherit_ftp_facts(self):
        from effort_predictor.extraction import RuleExtractor
        doc = copy.deepcopy(self.analysis["document"])
        doc["blocks"] = [{"block_id":"B1","kind":"paragraph","text":"新增访客预约功能","locator":{"body_index":1}}]
        ir = RuleExtractor().extract(doc,"OTHER","unknown",self.cfg)
        validate_ir(ir,doc)
        self.assertEqual(ir["products"],[])
        self.assertEqual(ir["changes"],[])
        self.assertIsNone(demo_grade(aggregate(ir),self.cfg)["development"])

    def test_images_flagged_without_claiming_ocr(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.docx"
            with ZipFile(path,"w") as z:
                z.writestr("word/document.xml",'<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>示例正文</w:t></w:r></w:p></w:body></w:document>')
                z.writestr("word/media/image1.png",b"unread image")
            parsed = parse_docx(path)
            self.assertIn("images_unread_requires_ocr",parsed["issues"])
            self.assertFalse(parsed["images"][0]["ocr_used"])


class DatasetTests(unittest.TestCase):
    def row(self,id_,time,family=None,content=None,confirmed="2025-01-15T00:00:00+08:00"):
        return {"requirement_id":id_,"family_id":family or id_,"content_fingerprint":content or id_,
                "estimation_as_of":time,"label_confirmed_at":confirmed}

    def test_family_crossing_time_boundary_is_quarantined(self):
        rows = [self.row("a","2025-01-01T00:00:00+08:00","f"),self.row("b","2025-02-01T00:00:00+08:00","f")]
        r = split_temporal(rows,"2025-01-31T23:59:59+08:00","2025-02-28T23:59:59+08:00")
        self.assertEqual(len(r["quarantine"]),2)
        self.assertEqual(r["train"],[])

    def test_duplicate_content_is_grouped_across_families(self):
        rows = [self.row("a","2025-01-01T00:00:00+08:00",content="duplicate"),self.row("b","2025-02-01T00:00:00+08:00",content="duplicate")]
        r = split_temporal(rows,"2025-01-31T23:59:59+08:00","2025-02-28T23:59:59+08:00")
        self.assertEqual(len(r["quarantine"]),2)

    def test_late_label_is_quarantined(self):
        r = split_temporal([self.row("a","2025-01-01T00:00:00+08:00",confirmed="2025-03-01T00:00:00+08:00")],"2025-01-31T23:59:59+08:00","2025-02-28T23:59:59+08:00")
        self.assertEqual(r["quarantine"][0]["quarantine_reason"],"label_not_available_at_partition_cutoff")

    def test_timezone_missing_rejected(self):
        with self.assertRaisesRegex(ValueError,"时区"):
            split_temporal([self.row("a","2025-01-01")],"2025-01-31T23:59:59+08:00","2025-02-28T23:59:59+08:00")

    def test_partition_overlap_rejected(self):
        a = self.row("a","2025-01-01T00:00:00+08:00","same")
        b = self.row("b","2025-02-01T00:00:00+08:00","same")
        with self.assertRaisesRegex(ValueError,"泄漏"):
            check_disjoint([a],[b])

    def test_metrics_capture_two_band_underestimate(self):
        names = ["ZERO","XS","S","M","L","XL"]
        prob = [{n:float(n == "S") for n in names}]
        result = classification_metrics(["L"],["S"],prob,names)
        self.assertEqual(result["severe_underestimate_rate_ge2"],1)
        self.assertEqual(result["mean_absolute_band_distance"],2)

    def test_empty_single_example_training_rejected(self):
        with self.assertRaisesRegex(ValueError,"非空"):
            validate_training_rows([],[],load_config())


@unittest.skipUnless(importlib.util.find_spec("sklearn"),"scikit-learn not installed")
class LearnerLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cfg["training"]["min_train_per_role"] = 3
        self.cfg["training"]["min_validation_per_role"] = 2
        if SAMPLE.is_file():
            fixture = SAMPLE
        else:
            temporary = tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
            fixture = Path(temporary.name)/'synthetic.txt'
            fixture.write_text('仅供工程检查的合成需求：显示访客预约信息。',encoding='utf-8')
        base = analyze_document(fixture,"TEST","unknown",self.cfg)["features"]
        self.rows = {}
        for split, count, month in (("train",12,1),("validation",4,2),("test",4,3)):
            rows = []
            for i in range(count):
                features = copy.deepcopy(base)
                features["business_logic_change_count"] = 1 + (i % 2) * 3
                id_ = f"{split}-{i}"
                rows.append({"requirement_id":id_,"family_id":id_,"content_fingerprint":id_,"split":split,
                             "estimation_as_of":f"2025-{month:02d}-01T00:00:00+08:00",
                             "label_confirmed_at":f"2025-{month:02d}-10T00:00:00+08:00",
                             "label_kind":"estimated","label_quality":"verified","extraction_quality":"verified","scope_version":"SCOPE_V1",
                             "development_hours":8 if i % 2 == 0 else 32,"testing_hours":4 if i % 2 == 0 else 16,
                             "features":features,"pipeline_fingerprint":"synthetic-test-only","summary":"示例简单变更" if i % 2 == 0 else "示例多个规则变更"})
            self.rows[split] = rows

    def test_two_role_fit_save_load_predict_and_test_evaluate(self):
        from effort_predictor.models import DualEffortClassifier
        # Missing one testing label must not discard the development label.
        self.rows["train"][0]["testing_hours"] = None
        model = DualEffortClassifier("logistic")
        report = model.fit(self.rows["train"],self.rows["validation"],self.cfg)
        self.assertEqual(model.metadata["roles"]["development"]["training_samples"],12)
        self.assertEqual(model.metadata["roles"]["testing"]["training_samples"],11)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "model"
            model.save(folder,report)
            loaded = DualEffortClassifier.load(folder)
            self.assertTrue((folder/'system_profiles_snapshot.json').is_file())
            self.assertEqual(Path(loaded.inference_config()['system_profiles']['path']),folder/'system_profiles_snapshot.json')
            result = loaded.predict(self.rows["test"][0]["features"],"synthetic-test-only")
            self.assertAlmostEqual(sum(result["development"]["probabilities"].values()),1)
            self.assertTrue(result["needs_human_review"])
            score = loaded.evaluate(self.rows["test"],"test")
            self.assertEqual(score["roles"]["testing"]["sample_count"],4)
            with self.assertRaisesRegex(ValueError,"版本不符"):
                loaded.predict(self.rows["test"][0]["features"],"wrong-extractor")
            with self.assertRaisesRegex(ValueError,"非空"):
                model.save(folder,report)

    @unittest.skipUnless(importlib.util.find_spec("catboost"), "CatBoost not installed")
    def test_catboost_fit_save_load_and_predict(self):
        from effort_predictor.models import DualEffortClassifier
        cfg=copy.deepcopy(self.cfg)
        cfg["training"]["catboost"]["iterations"]=8
        model=DualEffortClassifier("catboost")
        report=model.fit(self.rows["train"],self.rows["validation"],cfg)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"catboost"
            model.save(folder,report)
            loaded=DualEffortClassifier.load(folder)
            predicted=loaded.predict(self.rows["test"][0]["features"],"synthetic-test-only")
            self.assertAlmostEqual(sum(predicted["testing"]["probabilities"].values()),1)
            self.assertEqual(loaded.evaluate(self.rows["test"],"test")["roles"]["development"]["sample_count"],4)

    def test_mixed_label_kind_rejected(self):
        self.rows["train"][0]["label_kind"] = "actual"
        with self.assertRaisesRegex(ValueError,"口径"):
            validate_training_rows(self.rows["train"],self.rows["validation"],self.cfg)

    def test_unverified_extraction_rejected(self):
        self.rows["train"][0]["extraction_quality"] = "pending"
        with self.assertRaisesRegex(ValueError,"提取结果"):
            validate_training_rows(self.rows["train"],self.rows["validation"],self.cfg)

    def test_copied_documents_do_not_satisfy_sample_minimum(self):
        for row in self.rows["train"]:
            row["content_fingerprint"] = "same"
        with self.assertRaisesRegex(ValueError,"完全重复"):
            validate_training_rows(self.rows["train"],self.rows["validation"],self.cfg)

    def test_training_data_cannot_be_evaluated_as_test(self):
        from effort_predictor.models import DualEffortClassifier
        model = DualEffortClassifier("logistic")
        model.fit(self.rows["train"],self.rows["validation"],self.cfg)
        forged = copy.deepcopy(self.rows["train"])
        for row in forged:
            row["split"] = "test"
        with self.assertRaisesRegex(ValueError,"重叠"):
            model.evaluate(forged,"test")

    def test_validation_labels_from_future_cannot_inform_test(self):
        from effort_predictor.models import DualEffortClassifier
        for row in self.rows['validation']:row['label_confirmed_at']='2025-03-10T00:00:00+08:00'
        model=DualEffortClassifier('logistic')
        model.fit(self.rows['train'],self.rows['validation'],self.cfg)
        with self.assertRaisesRegex(ValueError,'估算时点'):
            model.evaluate(self.rows['test'],'test')

    def test_public_training_source_requires_rights_review(self):
        self.rows['train'][0].update(source_kind='public',source_ref='https://example.invalid',source_verified=True,license_review_status='pending')
        with self.assertRaisesRegex(ValueError,'许可'):
            validate_training_rows(self.rows['train'],self.rows['validation'],self.cfg)


if __name__ == "__main__":
    unittest.main()
