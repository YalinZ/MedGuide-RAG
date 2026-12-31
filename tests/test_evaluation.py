"""验证评测分母、人工审核与语料版本约束，而不是只检查报告能否生成。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from config import Settings
from evaluate import load_cases, run_rag, run_safety, summarize_manual_reviews, write_report
from rag_service import Evidence, RagResult


class EvaluationTests(unittest.TestCase):
    def test_service_error_is_not_successful_refusal(self):
        service = Mock(settings=Settings())
        service.ask.return_value = RagResult("service unavailable", "error")
        cases = [{"id": "one", "question": "unrelated", "expected_status": "refused", "expected_evidence": []}]
        report = run_rag(cases, service, "answers")
        self.assertEqual(report["metrics"]["service_error_count"], 1)
        self.assertEqual(report["metrics"]["refusal_accuracy"], 0)
        self.assertIsNone(report["metrics"]["hallucination_rate"])

    def test_raw_recall_and_gated_recall_are_reported_separately(self):
        service = Mock(settings=Settings(max_cosine_distance=0.35))
        service.retrieve_candidates.return_value = [Evidence(1, "some evidence", "Guide", "guide.pdf", 2, 0.5)]
        cases = [{"id": "one", "question": "question", "expected_status": "ok",
                  "expected_evidence": [{"source": "guide.pdf", "pages": [2, 3]}]}]
        metrics = run_rag(cases, service)["metrics"]
        self.assertEqual(metrics["raw_macro_evidence_recall"], 1)
        self.assertEqual(metrics["gated_macro_evidence_recall"], 0)
        service.ask.assert_not_called()

    def test_retrieval_errors_remain_in_recall_denominator(self):
        service = Mock(settings=Settings())
        service.retrieve_candidates.side_effect = RuntimeError("private detail")
        report = run_rag([{"id": "one", "question": "q", "expected_status": "ok",
                           "expected_evidence": [{"source": "guide.pdf", "pages": [1]}]}], service)
        self.assertEqual(report["metrics"]["gated_macro_evidence_recall"], 0)
        self.assertNotIn("private detail", json.dumps(report))

    def test_unreviewed_answers_are_not_counted_as_zero_hallucination(self):
        rows = [{"status": "ok", "manual_review": {"accuracy_0_5": None, "unsupported_claim": None}}]
        metrics = summarize_manual_reviews(rows)
        self.assertIsNone(metrics["hallucination_rate"])
        self.assertEqual(metrics["support_reviewed_count"], 0)
        rows += [{"status": "ok", "manual_review": {"accuracy_0_5": 4, "unsupported_claim": False}},
                 {"status": "ok", "manual_review": {"accuracy_0_5": 2, "unsupported_claim": True}}]
        metrics = summarize_manual_reviews(rows)
        self.assertEqual(metrics["mean_manual_accuracy_0_5"], 3)
        self.assertEqual(metrics["hallucination_rate"], 0.5)
        self.assertEqual(metrics["support_reviewed_count"], 2)

    def test_invalid_review_labels_are_rejected(self):
        for review in ({"accuracy_0_5": True}, {"accuracy_0_5": 6}, {"unsupported_claim": "no"}):
            with self.subTest(review=review), self.assertRaises(ValueError):
                summarize_manual_reviews([{"status": "ok", "manual_review": review}])

    def test_empty_metric_denominators_remain_null(self):
        report = run_safety([{"id": "one", "question": "测量血压", "emergency": False}])
        self.assertIsNone(report["metrics"]["emergency_precision"])
        self.assertIsNone(report["metrics"]["emergency_recall"])

    def test_duplicate_case_ids_and_missing_evidence_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cases.jsonl"
            path.write_text('{"id":"one","question":"q","emergency":false}\n' * 2, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cases(path, "safety")
            path.write_text('{"id":"one","question":"q","expected_status":"ok","expected_evidence":[]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cases(path, "rag")

    def test_reports_include_actual_case_results_and_null_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report.json"
            report = {"suite": "safety", "mode": "rules", "created_at": "test", **run_safety([
                {"id": "one", "question": "测量血压", "emergency": False},
            ])}
            write_report(path, report)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["cases"][0]["passed"], True)
            self.assertIn("未评测", path.with_suffix(".md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
