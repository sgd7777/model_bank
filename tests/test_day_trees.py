"""Mathematical boundary and isolation checks. No requirement samples or model fixtures."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

from sklearn.metrics import precision_recall_fscore_support
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from effort_predictor.classification_metrics import classification_metrics
from effort_predictor.common import digest, load_config
from effort_predictor.day_trees import (
    _export, _matrix, _partitions, _predict, band_for_days,
)


class DayBandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config()
        cls.names = [b["name"] for b in cls.config["bands"]]
        cls.thresholds = [b["upper_days"] for b in cls.config["bands"][:-1]]

    def test_exact_boundaries_and_null(self):
        for i, boundary in enumerate(self.thresholds):
            self.assertEqual(band_for_days(str(boundary), self.config), self.names[i])
            self.assertEqual(band_for_days(math.nextafter(boundary, math.inf), self.config), self.names[i + 1])
        for missing in (None, "", "  "):
            self.assertIsNone(band_for_days(missing, self.config))
        for invalid in (-1, float("inf"), float("nan"), True, "NaN"):
            with self.assertRaises(ValueError):
                band_for_days(invalid, self.config)

    def test_json_tree_export_matches_sklearn_at_splits(self):
        # Use the configured upper bounds as mathematical knots, not effort observations.
        points = [[x] for x in self.thresholds]
        tree = DecisionTreeClassifier(random_state=42).fit(points, range(len(points)))
        exported = json.loads(json.dumps(_export(tree, self.names)))
        check = points + [[node["threshold"]] for node in exported if "threshold" in node]
        self.assertEqual([_predict(exported, point) for point in check],
                         [self.names[i] for i in tree.predict(check)])

    def test_metric_denominators_and_axes(self):
        truth, predicted = self.names[:-1], self.names[1:]
        result = classification_metrics(truth, predicted, self.names)
        self.assertEqual(result["confusion_matrix_true_rows"][0][1], 1)
        self.assertEqual(result["confusion_matrix_true_rows"][1][0], 0)
        self.assertEqual(result["per_class"][self.names[-1]]["support"], 0)
        self.assertEqual(result["macro_f1"], 0)
        self.assertIsNone(classification_metrics([], [], self.names)["macro_f1"])
        with self.assertRaises(ValueError):
            classification_metrics(truth, [], self.names)
        with self.assertRaises(ValueError):
            classification_metrics(truth, predicted, self.names[:-1])

    def test_macro_against_sklearn_for_missing_bands(self):
        truth = self.names[:-1] + self.names[:2]
        predicted = self.names[:-1] + self.names[2:4]
        result = classification_metrics(truth, predicted, self.names)
        for labels, report in ((None, result), (self.names, result["all_bands"])):
            expected = precision_recall_fscore_support(truth, predicted, labels=labels,
                                                       average="macro", zero_division=0)
            for name, metric in zip(("macro_precision", "macro_recall", "macro_f1"), expected):
                self.assertAlmostEqual(report[name], metric)

    def test_no_label_columns_or_pipeline_drift(self):
        for forbidden in ("development_days", "fx_testing_days", "fx_effort", "fx_request_id", "fx_target"):
            with self.assertRaises(ValueError):
                _matrix([], [forbidden], None)
        with self.assertRaisesRegex(ValueError, "流水线"):
            _matrix([{}], ["fx_count"], digest(self.config))
        with self.assertRaisesRegex(ValueError, "有限数值"):
            _matrix([{"features": {"fx_count": math.inf}}], ["fx_count"], None)

    def test_no_cross_split_or_duplicate_content(self):
        # Only partition keys are needed. No feature vectors or training labels.
        rows = [{"request_id": k, "content_fingerprint": digest(k)} for k in self.names[:2]]
        labels = [{"request_id": k, "family_id": digest(k), "split": "test"} for k in self.names[:2]]
        with self.assertRaisesRegex(ValueError, "重复"):
            _partitions(rows + rows, labels, {}, ("train",))
        with self.assertRaisesRegex(ValueError, "指纹"):
            _partitions([rows[0], dict(rows[1], content_fingerprint=digest(self.names[0]))], labels, {}, ("train",))
        conflicting = dict(labels[1], family_id=labels[0]["family_id"], split="train")
        with self.assertRaisesRegex(ValueError, "跨分区"):
            _partitions(rows, [labels[0], conflicting], {}, ("train",))
        with self.assertRaisesRegex(ValueError, "复核"):
            _partitions(rows, labels, {}, ("test",))


if __name__ == "__main__":
    unittest.main()
