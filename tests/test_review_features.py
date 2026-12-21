import csv
from pathlib import Path
import tempfile
import unittest

from classifier.scripts.review_features import export
from effort_predictor.common import load_config, write_json
from effort_predictor.pipeline import analyze_document

ROOT = Path(__file__).resolve().parents[1]


class ReviewExportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.csv = self.root / "review.csv"
        document = next(iter((ROOT / "pipeline/data/reference").glob("*.docx")), None)
        if document is None:
            self.skipTest("Requires approved local reference document")
        self.sample = analyze_document(document, "A", "unknown", load_config())

    def add_doc(self, name, rid, wrapped=False):
        folder = self.root / name
        ir = self.sample["requirement"]
        ir["metadata"]["requirement_id"] = rid
        write_json(folder / "requirement.json", ir)
        features = self.sample["features"]
        write_json(folder / "features.json", {"values": features} if wrapped else features)

    def test_single_and_do_not_overwrite(self):
        self.add_doc(".", "=A", True)
        self.assertEqual(export(self.root, self.csv), 1)
        with self.csv.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0]["需求ID"], "'=A")
        self.assertTrue(all(r["复核状态"] == "待复核" for r in rows))
        self.assertNotIn("ui_objects_count_observed", str(rows))
        self.assertTrue(any(row["候选原文块"] for row in rows))
        with self.assertRaises(FileExistsError):
            export(self.root, self.csv)

    def test_prepared_and_batch(self):
        self.add_doc("A", "A")
        self.add_doc("B", "B")
        write_json(self.root / "index.json", [{"directory": i, "requirement_id": i} for i in "AB"])
        self.assertEqual(export(self.root, self.csv), 2)
        (self.root / "index.json").unlink()
        index = {"documents": [{"output": i, "status": "complete"} for i in "AB"]}
        write_json(self.root / "batch_index.json", index)
        self.assertEqual(export(self.root, self.root / "batch.csv"), 2)
        index["documents"][1]["status"] = "failed"
        write_json(self.root / "batch_index.json", index)
        with self.assertRaises(ValueError):
            export(self.root, self.root / "partial.csv")

    def test_ambiguous_index(self):
        self.add_doc("A", "A")
        for directory, rid in [("A", "wrong"), ("..", "A")]:
            write_json(self.root / "index.json", [{"directory": directory, "requirement_id": rid}])
            with self.assertRaises(ValueError):
                export(self.root, self.csv)
            self.assertFalse(self.csv.exists())
