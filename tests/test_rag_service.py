"""Behavioral regression tests; no API calls, model downloads or persistent DB access."""

import json
import unittest
from dataclasses import replace
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import Mock, patch

from config import INDEX_SCHEMA_VERSION, PROJECT_ROOT, Settings
from rag_service import RagService, get_service, medical_rag_query

SOURCE_TEXT = "Alpha evidence describes the supported condition and its limitations."


def response(payload, status=HTTPStatus.OK):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(status_code=status, output=SimpleNamespace(text=text))


def answer_payload(source_id=1, quote=SOURCE_TEXT):
    return {"answerable": True, "claims": [
        {"text": "Supported condition with limitations.", "evidence": [
            {"source_id": source_id, "quote": quote},
        ]},
    ]}


def fake_collection(distances=None):
    collection = Mock()
    collection.metadata = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "distance_metric": "cosine",
        "embedding_model": Settings().embedding_model,
        "index_status": "ready",
    }
    collection.configuration = {"hnsw": {"space": "cosine"}}
    collection.count.return_value = 1
    collection.query.return_value = {
        "documents": [[SOURCE_TEXT]],
        "metadatas": [[{"guide_title": "测试指南 2026", "source": "guide.pdf", "pdf_page": 7}]],
        "distances": [distances if distances is not None else [0.2]],
    }
    return collection


class SettingsTests(unittest.TestCase):
    def test_shared_environment_and_project_relative_paths(self):
        with patch.dict("os.environ", {
            "DASHSCOPE_API_KEY": "unit-test-secret", "RAG_MODEL": "test-model",
            "RAG_DB_PATH": "relative-db", "RAG_COLLECTION": "test_collection",
            "RAG_TOP_K": "2", "RAG_MAX_COSINE_DISTANCE": "0.25",
            "RAG_API_TIMEOUT": "5",
        }, clear=True):
            settings = Settings.from_env()
        self.assertEqual(settings.db_path, PROJECT_ROOT / "relative-db")
        self.assertEqual((settings.model, settings.collection_name, settings.top_k),
                         ("test-model", "test_collection", 2))
        self.assertEqual(settings.max_cosine_distance, 0.25)
        self.assertEqual(settings.api_timeout, 5)
        self.assertNotIn("unit-test-secret", repr(settings))

    def test_invalid_environment_rejected(self):
        for key, value in (("RAG_TOP_K", "0"), ("RAG_TOP_K", "abc"),
                           ("RAG_MAX_COSINE_DISTANCE", "nan"),
                           ("RAG_MAX_COSINE_DISTANCE", "2.1"),
                           ("RAG_API_TIMEOUT", "inf"), ("RAG_API_TIMEOUT", "0")):
            with self.subTest(key=key, value=value), patch.dict("os.environ", {key: value}, clear=True):
                with self.assertRaises(ValueError):
                    Settings.from_env()

    def test_cli_exports_same_query_function(self):
        import query
        self.assertIs(query.medical_rag_query, medical_rag_query)

    def test_bad_configuration_is_shown_without_initializing_a_database(self):
        get_service.cache_clear()
        try:
            with patch.dict("os.environ", {"RAG_TOP_K": "bad"}, clear=True):
                self.assertIn("配置无效", medical_rag_query("alpha"))
        finally:
            get_service.cache_clear()


class RagServiceTests(unittest.TestCase):
    def setUp(self):
        self.collection = fake_collection()
        self.generator = Mock(return_value=response(answer_payload()))
        self.settings = Settings(api_key="test-key")
        self.service = RagService(self.settings, self.collection, self.generator)

    def test_valid_answer_uses_database_labels_and_exact_quotation(self):
        result = self.service.ask("alpha?")
        self.assertEqual(result.status, "ok")
        rendered = result.to_markdown()
        for expected in ("[1]", "测试指南 2026", "PDF 第 7 页", "guide", SOURCE_TEXT):
            # Literal Markdown escaping adds a backslash to punctuation.
            self.assertIn(expected.replace(".", r"\."), rendered)
        kwargs = self.generator.call_args.kwargs
        self.assertEqual((kwargs["api_key"], kwargs["model"]), ("test-key", self.settings.model))
        self.assertEqual(kwargs["request_timeout"], 30)
        payload = json.loads(kwargs["messages"][1]["content"])
        self.assertEqual(payload["evidence"], [{"id": 1, "text": SOURCE_TEXT}])
        self.assertNotIn("pdf_page", payload["evidence"][0])
        self.assertEqual(self.collection.query.call_args.kwargs["n_results"], 1)

    def test_distant_retrieval_never_invokes_generator(self):
        self.collection.query.return_value["distances"] = [[0.36]]
        self.assertEqual(self.service.ask("unrelated question").status, "refused")
        self.generator.assert_not_called()

    def test_exact_threshold_is_accepted_and_custom_threshold_is_used(self):
        self.collection.query.return_value["distances"] = [[0.35]]
        self.assertEqual(self.service.ask("alpha").status, "ok")
        self.service.settings = replace(self.settings, max_cosine_distance=0.1)
        self.generator.reset_mock()
        self.assertEqual(self.service.ask("alpha").status, "refused")
        self.generator.assert_not_called()

    def test_empty_collection_does_not_query_or_generate(self):
        self.collection.count.return_value = 0
        self.assertEqual(self.service.ask("alpha").status, "refused")
        self.collection.query.assert_not_called()
        self.generator.assert_not_called()

    def test_empty_retrieval_does_not_generate(self):
        self.collection.query.return_value = {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        self.assertEqual(self.service.ask("alpha").status, "refused")
        self.generator.assert_not_called()

    def test_legacy_incomplete_or_wrong_model_index_rejected(self):
        variants = ({}, {"schema_version": 1}, {"index_status": "building"},
                    {"distance_metric": "l2"}, {"embedding_model": "another-model"})
        original = self.collection.metadata.copy()
        for variant in variants:
            with self.subTest(variant=variant):
                self.collection.metadata = {} if not variant else {**original, **variant}
                result = self.service.ask("alpha")
                self.assertEqual(result.status, "error")
                self.assertIn("新版索引", result.answer)
        self.generator.assert_not_called()

    def test_actual_distance_metric_checked_even_when_label_claims_cosine(self):
        self.collection.configuration = {"hnsw": {"space": "l2"}}
        self.assertEqual(self.service.ask("alpha").status, "error")
        self.generator.assert_not_called()

    def test_missing_or_invalid_source_metadata_never_reaches_generator(self):
        for metadata in (None, {}, {"guide_title": "x", "source": "x", "pdf_page": 0},
                         {"guide_title": "x", "source": "x", "pdf_page": True}):
            with self.subTest(metadata=metadata):
                self.collection.query.return_value["metadatas"] = [[metadata]]
                self.assertEqual(self.service.ask("alpha").status, "error")
        self.generator.assert_not_called()

    def test_malformed_retrieval_and_nonfinite_distance_fail_closed(self):
        for data in ({"documents": [[SOURCE_TEXT]], "metadatas": [[]], "distances": [[0.1]]},
                     {"documents": None}, None):
            with self.subTest(data=data):
                self.collection.query.return_value = data
                self.assertEqual(self.service.ask("alpha").status, "error")
        self.collection.query.return_value = fake_collection([float("nan")]).query.return_value
        self.assertEqual(self.service.ask("alpha").status, "error")
        self.generator.assert_not_called()

    def test_retrieval_error_is_actionable_and_does_not_expose_details(self):
        self.collection.query.side_effect = RuntimeError("secret detail")
        result = self.service.ask("alpha")
        self.assertEqual(result.status, "error")
        self.assertNotIn("secret detail", result.answer)
        self.generator.assert_not_called()

    def test_explicit_model_insufficiency_has_no_citations(self):
        self.generator.return_value = response({"answerable": False, "claims": []})
        result = self.service.ask("alpha and an unsupported subquestion")
        self.assertEqual((result.status, result.references), ("refused", ()))

    def test_invalid_citations_and_fabricated_quotes_fail_closed(self):
        payloads = [answer_payload(source_id=n) for n in (0, 2, True, "1")]
        payloads += [answer_payload(quote="An invented excerpt not in the document."),
                     answer_payload(quote="Alpha"), answer_payload(quote="")]
        payloads += [{"answerable": True, "claims": []}, {"answerable": "true", "claims": []},
                     {"answerable": True, "claims": [{"text": "No evidence"}]},
                     {"answerable": True, "claims": [None]}, "not JSON", "[1,2,3]"]
        for payload in payloads:
            with self.subTest(payload=payload):
                self.generator.return_value = response(payload)
                result = self.service.ask("alpha")
                self.assertEqual((result.status, result.references), ("refused", ()))

    def test_one_unsupported_claim_rejects_whole_answer(self):
        payload = answer_payload()
        payload["claims"].append({"text": "Unsupported", "evidence": []})
        self.generator.return_value = response(payload)
        result = self.service.ask("alpha")
        self.assertEqual(result.status, "refused")
        self.assertNotIn("Supported condition", result.answer)

    def test_model_cannot_insert_its_own_reference_number(self):
        payload = answer_payload()
        payload["claims"][0]["text"] = "Claim [999]"
        self.generator.return_value = response(payload)
        self.assertEqual(self.service.ask("alpha").status, "refused")

    def test_only_cited_sources_are_displayed(self):
        self.collection.count.return_value = 2
        rows = self.collection.query.return_value
        rows["documents"][0].append("Other unreferenced evidence for the question.")
        rows["metadatas"][0].append({"guide_title": "Other", "source": "other.pdf", "pdf_page": 8})
        rows["distances"][0].append(0.1)
        result = self.service.ask("alpha")
        self.assertEqual(len(result.references), 1)
        self.assertNotIn("other.pdf", result.to_markdown())

    def test_whitespace_only_pdf_layout_differences_are_accepted(self):
        self.collection.query.return_value["documents"] = [[SOURCE_TEXT.replace(" ", "\n")]]
        self.assertEqual(self.service.ask("alpha").status, "ok")

    def test_missing_key_empty_and_long_inputs_do_not_touch_database(self):
        for question in ("", "  ", "x" * 4001, None):
            with self.subTest(question_type=type(question).__name__):
                self.assertEqual(self.service.ask(question).status, "error")
        self.service.settings = replace(self.settings, api_key="")
        self.assertEqual(self.service.ask("alpha").status, "error")
        self.collection.query.assert_not_called()
        self.generator.assert_not_called()

    def test_api_failures_do_not_expose_upstream_messages(self):
        self.generator.return_value = response("secret detail", status=401)
        self.assertEqual(self.service.ask("alpha").status, "error")
        self.generator.side_effect = TimeoutError("secret detail")
        result = self.service.ask("alpha")
        self.assertEqual(result.status, "error")
        self.assertNotIn("secret detail", result.answer)

    def test_empty_model_output_is_a_service_error(self):
        self.generator.return_value = response("")
        self.assertEqual(self.service.ask("alpha").status, "error")


if __name__ == "__main__":
    unittest.main()
