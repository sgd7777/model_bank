from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from data.real.scripts.aggregate_effort_worklogs import SCOPE_FIELDS, WORKLOG_FIELDS, aggregate_worklogs
from effort_predictor.dataset import load_manifest


class ActualWorklogAggregationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.scope = {
            "requirement_id": "REQ-1", "document_version": "v1", "scope_version": "SCOPE_V1",
            "development_status": "complete", "testing_status": "unknown", "scope_source": "review-42",
            "scope_confirmed_at": "2026-01-05T16:00:00+08:00", "reviewer_id": "reviewer-1",
        }
        self.log = {
            "worklog_id": "W1", "requirement_id": "REQ-1", "document_version": "v1",
            "scope_version": "SCOPE_V1", "activity_code": "DEV_UNIT_TEST", "effort_seconds": "3600",
            "started_at": "2026-01-04T09:00:00+08:00", "recorded_at": "2026-01-04T10:30:00+08:00",
            "evidence_ref": "timesheet-W1",
        }

    def fixture_csv(self, filename, fields, rows):
        path = self.folder / filename
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def aggregate(self, logs, mark_verified=False):
        scope = self.fixture_csv("scope.csv", SCOPE_FIELDS, [self.scope])
        worklogs = self.fixture_csv("worklogs.csv", WORKLOG_FIELDS, logs)
        labels, report = aggregate_worklogs(scope, worklogs, mark_verified)
        return labels[0], report

    def test_deduplicates_and_keeps_unknown_role_empty(self):
        label, report = self.aggregate([self.log, self.log.copy()])
        self.assertEqual(label["development_hours"], "1")
        self.assertEqual(label["testing_hours"], "")
        self.assertEqual(label["label_quality"], "pending")
        self.assertEqual(report["exact_duplicates_ignored"], 1)
        self.assertEqual(label["label_confirmed_at"], "")
        self.assertEqual(label["document_version"], "v1")

    def test_only_explicit_human_review_and_confirmed_zero_emit_verified_zero(self):
        self.scope["testing_status"] = "confirmed_zero"
        label, report = self.aggregate([self.log], mark_verified=True)
        self.assertEqual(label["testing_hours"], "0")
        self.assertEqual(label["label_quality"], "verified")
        self.assertEqual(report["verified_both_roles"], 1)
        self.assertIn("reviewer-1", label["source_locator"])
        self.scope["reviewer_id"] = ""
        with self.assertRaisesRegex(ValueError, "reviewer_id"):
            self.aggregate([self.log], mark_verified=True)

    def test_shared_activity_requires_adjudication_instead_of_a_guessed_split(self):
        self.scope["testing_status"] = "complete"
        label, report = self.aggregate([self.log, {**self.log, "worklog_id": "W2", "activity_code": "SHARED"}], True)
        self.assertEqual((label["development_hours"], label["testing_hours"]), ("", ""))
        self.assertEqual(label["label_quality"], "pending")
        self.assertEqual(report["requirements_requiring_adjudication"], 1)
        self.assertEqual(report["rows"][0]["issues"][0]["reason"], "activity_needs_adjudication")

    def test_rejects_conflicts_and_version_mismatch(self):
        with self.assertRaisesRegex(ValueError, "worklog_id"):
            self.aggregate([self.log, {**self.log, "effort_seconds": "7200"}])
        with self.assertRaisesRegex(ValueError, "document_version"):
            self.aggregate([{**self.log, "document_version": "v2"}])
        with self.assertRaisesRegex(ValueError, "scope_version"):
            self.aggregate([{**self.log, "scope_version": "SCOPE_V2"}])

    def test_late_worklog_blocks_verification(self):
        label, report = self.aggregate([
            {**self.log, "recorded_at": "2026-01-07T12:00:00+08:00"},
        ], True)
        self.assertEqual(label["label_quality"], "pending")
        self.assertEqual(report["rows"][0]["issues"][0]["reason"], "scope_review_before_last_worklog")

    def test_exported_worklog_labels_cannot_bind_another_document_version(self):
        label, _ = self.aggregate([self.log], mark_verified=True)
        labels = self.fixture_csv("labels.csv", list(label), [label])
        document = {"requirement_id": "REQ-1", "family_id": "FAM-1", "system_id": "unknown",
                    "document_path": "example.docx", "document_version": "v2",
                    "estimation_as_of": "2026-01-03T09:00:00+08:00", "extraction_quality": "verified"}
        manifest = self.fixture_csv("manifest.csv", list(document), [document])
        with self.assertRaisesRegex(ValueError, "文档版本与工时标签版本不同"):
            load_manifest(manifest, labels)


if __name__ == "__main__":
    unittest.main()
