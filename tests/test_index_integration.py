"""Real PDF/Chroma tests with deterministic local embeddings and temporary files."""

import json
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chromadb
import fitz
from chromadb.api.types import EmbeddingFunction
from chromadb.config import Settings as ChromaSettings

from config import PROJECT_ROOT, Settings
from data_prep import extract_pdf_chunks
from rag_service import RagService
from index_registry import active_collection_name, index_writer_lock, read_registry, registry_path
from vector_store import build_index, load_guides, rollback_index


class TestEmbedding(EmbeddingFunction):
    """Orthogonal vectors for alpha/beta, without any network or model files."""

    def __init__(self):
        self.call_sizes = []

    def __call__(self, input):
        self.call_sizes.append(len(input))
        return [[1.0, 0.0] if "alpha" in text.lower() else [0.0, 1.0] for text in input]

    @staticmethod
    def name():
        return "local-test-embedding"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return TestEmbedding()


def write_pdf(path, pages):
    with fitz.open() as doc:
        for text in pages:
            page = doc.new_page()
            page.insert_text((50, 50), text)
        doc.save(path)


class PdfTests(unittest.TestCase):
    def test_page_boundaries_titles_and_stable_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "guide.pdf"
            write_pdf(path, ["Alpha evidence on the first PDF page.", "Beta evidence on the second PDF page."])
            chunks = extract_pdf_chunks(path, "Test guideline 2026")
            self.assertEqual([c.metadata["pdf_page"] for c in chunks], [1, 2])
            self.assertTrue(all(c.metadata["guide_title"] == "Test guideline 2026" for c in chunks))
            self.assertTrue(all(c.metadata["source"] == "guide.pdf" for c in chunks))
            self.assertNotIn("Beta", chunks[0].text)
            self.assertEqual(chunks, extract_pdf_chunks(path, "Test guideline 2026"))

    def test_empty_image_only_pdf_is_not_silently_indexed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "blank.pdf"
            write_pdf(path, [""])
            with self.assertRaisesRegex(ValueError, "OCR"):
                extract_pdf_chunks(path, "Blank")

    def test_manifest_validation_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest = Path(folder) / "guides.json"
            manifest.write_text('[{"path":"guide.pdf", "title":"Guide 2026"}]', encoding="utf-8")
            # Windows CI 的 TEMP 可能使用 RUNNER~1 等短路径；契约比较的是规范路径。
            expected_path = (Path(folder) / "guide.pdf").resolve()
            self.assertEqual(load_guides(manifest), [(expected_path, "Guide 2026")])
            for invalid in ([], {}, [{"path": "guide.pdf"}],
                            [{"path": "guide.pdf", "title": " "}],
                            [{"path": "guide.pdf", "title": "A"}, {"path": "guide.pdf", "title": "B"}]):
                manifest.write_text(json.dumps(invalid), encoding="utf-8")
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    load_guides(manifest)


class IndexIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.pdf = self.root / "guide.pdf"
        write_pdf(self.pdf, ["Alpha evidence on the first PDF page.", "Beta evidence on the second PDF page."])
        self.manifest = self.root / "guides.json"
        self.manifest.write_text(json.dumps([
            {"path": "guide.pdf", "title": "Test guideline 2026"},
        ]), encoding="utf-8")
        self.settings = Settings(api_key="fake-key", db_path=self.root / "db", embedding_model="local-test-embedding")
        self.client = chromadb.PersistentClient(
            path=str(self.settings.db_path), settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.legacy = self.client.create_collection("medical_docs", embedding_function=None)
        self.legacy.add(ids=["old"], documents=["Legacy record"], embeddings=[[1.0, 0.0]])
        self.client_patch = patch("chromadb.PersistentClient", return_value=self.client)
        self.embedding_patch = patch(
            "chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction",
            return_value=TestEmbedding(),
        )
        self.client_patch.start()
        self.embedding_factory = self.embedding_patch.start()

    def tearDown(self):
        self.embedding_patch.stop()
        self.client_patch.stop()
        # Release SQLite handles before removing the temporary directory on Windows.
        self.client._system.stop()
        self.client.clear_system_cache()
        self.temp.cleanup()

    def collection(self):
        return self.client.get_collection(active_collection_name(self.settings), embedding_function=TestEmbedding())

    def test_pdf_to_cosine_retrieval_to_verified_page_reference(self):
        self.assertEqual(build_index(self.settings, self.manifest), 2)
        collection = self.collection()
        self.assertEqual(collection.configuration["hnsw"]["space"], "cosine")
        self.assertEqual(collection.metadata["index_status"], "ready")

        def generate(**kwargs):
            items = json.loads(kwargs["messages"][1]["content"])["evidence"]
            self.assertEqual(len(items), 1)  # Orthogonal page 2 is filtered out.
            return SimpleNamespace(status_code=200, output=SimpleNamespace(text=json.dumps({
                "answerable": True, "claims": [{
                    "text": "Alpha evidence is on the first page.",
                    "evidence": [{"source_id": items[0]["id"], "quote": items[0]["text"].strip()}],
                }],
            })))

        # Exercise lazy connection and the same embedding factory as production.
        result = RagService(self.settings, generator=generate).ask("alpha")
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.references[0].evidence.page, 1)
        self.assertIn("Test guideline 2026", result.to_markdown())
        self.assertEqual(self.legacy.get()["ids"], ["old"])

    def test_unchanged_input_reuses_index_without_reembedding(self):
        build_index(self.settings, self.manifest)
        name = active_collection_name(self.settings)
        self.embedding_factory.reset_mock()
        self.assertEqual(build_index(self.settings, self.manifest), 2)
        self.assertEqual(active_collection_name(self.settings), name)
        self.embedding_factory.assert_not_called()
        self.assertEqual(len(read_registry(self.settings)["history"]), 1)

    def test_changed_input_requires_explicit_rebuild(self):
        build_index(self.settings, self.manifest)
        self.manifest.write_text('[{"path":"guide.pdf","title":"Changed title"}]', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "--rebuild"):
            build_index(self.settings, self.manifest)
        self.assertEqual(self.collection().count(), 2)
        self.assertEqual(self.legacy.count(), 1)

    def test_rebuild_replaces_selected_index_and_preserves_legacy(self):
        build_index(self.settings, self.manifest)
        previous_ids = self.collection().get()["ids"]
        replacement = self.root / "replacement.pdf"
        write_pdf(replacement, ["Alpha replacement evidence and updated limitations."])
        self.manifest.write_text(json.dumps([
            {"path": "replacement.pdf", "title": "Updated guideline 2027"},
        ]), encoding="utf-8")
        self.assertEqual(build_index(self.settings, self.manifest, rebuild=True), 1)
        collection = self.collection()
        self.assertEqual(collection.count(), 1)
        self.assertFalse(set(collection.get()["ids"]) & set(previous_ids))
        self.assertEqual(collection.get()["metadatas"][0]["guide_title"], "Updated guideline 2027")
        self.assertEqual(self.legacy.get()["ids"], ["old"])

    def test_parse_failure_does_not_remove_existing_index(self):
        build_index(self.settings, self.manifest)
        self.manifest.write_text('[{"path":"missing.pdf", "title":"Missing"}]', encoding="utf-8")
        with self.assertRaises(FileNotFoundError):
            build_index(self.settings, self.manifest, rebuild=True)
        self.assertEqual(self.collection().count(), 2)

    def test_incomplete_write_is_rejected_by_query_service(self):
        from chromadb.api.models.Collection import Collection

        with patch.object(Collection, "add", side_effect=RuntimeError("simulated failure")):
            with self.assertRaises(RuntimeError):
                build_index(self.settings, self.manifest)
        self.assertIsNone(read_registry(self.settings))
        incomplete = next(item for item in self.client.list_collections() if item.name != "medical_docs")
        self.assertEqual(incomplete.metadata["index_status"], "building")
        result = RagService(self.settings, incomplete).ask("alpha")
        self.assertEqual(result.status, "error")

    def test_failed_update_keeps_active_version_queryable(self):
        from chromadb.api.models.Collection import Collection

        build_index(self.settings, self.manifest)
        before = read_registry(self.settings)
        with patch.object(Collection, "add", side_effect=RuntimeError("write failed")):
            with self.assertRaises(RuntimeError):
                build_index(self.settings, self.manifest, rebuild=True)
        self.assertEqual(read_registry(self.settings), before)
        self.assertEqual(self.collection().count(), 2)
        self.assertEqual(self.collection().metadata["index_status"], "ready")

    def test_publish_failure_leaves_old_pointer_and_old_data(self):
        build_index(self.settings, self.manifest)
        before = read_registry(self.settings)
        with patch("vector_store.publish_registry", side_effect=PermissionError("publish failed")):
            with self.assertRaises(PermissionError):
                build_index(self.settings, self.manifest, rebuild=True)
        self.assertEqual(read_registry(self.settings), before)
        self.assertEqual(self.collection().count(), 2)

    def test_live_reader_follows_publish_and_rollback_without_restart(self):
        build_index(self.settings, self.manifest)
        service = RagService(self.settings)
        old_handle = service._get_collection()
        old_name = old_handle.name
        self.manifest.write_text('[{"path":"guide.pdf","title":"New title"}]', encoding="utf-8")
        build_index(self.settings, self.manifest, rebuild=True)
        new_handle = service._get_collection()
        self.assertNotEqual(old_name, new_handle.name)
        self.assertEqual(new_handle.get()["metadatas"][0]["guide_title"], "New title")
        self.assertEqual(old_handle.count(), 2)  # 已开始的请求仍可读旧快照。
        rollback_index(self.settings, old_name)
        self.assertEqual(service._get_collection().name, old_name)
        self.assertEqual(new_handle.count(), 2)

    def test_concurrent_writer_is_rejected_and_lock_is_released(self):
        with index_writer_lock(self.settings):
            with self.assertRaisesRegex(RuntimeError, "更新任务"):
                build_index(self.settings, self.manifest)
        self.assertEqual(build_index(self.settings, self.manifest), 2)

    def test_unknown_rollback_cannot_change_active_version(self):
        build_index(self.settings, self.manifest)
        before = read_registry(self.settings)
        with self.assertRaises(ValueError):
            rollback_index(self.settings, "unknown")
        self.assertEqual(read_registry(self.settings), before)

    def test_explicit_rebuild_can_recover_a_corrupted_count_marker(self):
        build_index(self.settings, self.manifest)
        collection = self.collection()
        collection.modify(metadata={**collection.metadata, "chunk_count": 999})
        with self.assertRaisesRegex(ValueError, "记录数异常"):
            build_index(self.settings, self.manifest)
        self.assertEqual(build_index(self.settings, self.manifest, rebuild=True), 2)
        self.assertEqual(self.collection().metadata["chunk_count"], 2)

    def test_reader_detects_snapshot_published_by_another_process(self):
        """跨进程检查实际 Chroma 元数据可见性，避免只在同一个客户端里自证热切换。"""
        build_index(self.settings, self.manifest)
        service = RagService(self.settings)
        old_name = service._get_collection().name
        self.manifest.write_text('[{"path":"guide.pdf","title":"Published by another process"}]', encoding="utf-8")
        script = """
import os, sys
os.environ['ANONYMIZED_TELEMETRY'] = 'False'
sys.path.insert(0, str(__import__('pathlib').Path.cwd() / 'tests'))
from pathlib import Path
from unittest.mock import patch
from config import Settings
from test_index_integration import TestEmbedding
from vector_store import build_index
with patch('chromadb.utils.embedding_functions.SentenceTransformerEmbeddingFunction', return_value=TestEmbedding()):
    build_index(Settings(db_path=Path(sys.argv[1]), embedding_model='local-test-embedding'), Path(sys.argv[2]), rebuild=True)
"""
        process = subprocess.run(
            [sys.executable, "-X", "utf8", "-c", script, str(self.settings.db_path), str(self.manifest)],
            cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", timeout=60,
        )
        self.assertEqual(process.returncode, 0, process.stderr)
        current = service._get_collection()
        self.assertNotEqual(current.name, old_name)
        self.assertEqual(current.get()["metadatas"][0]["guide_title"], "Published by another process")
        self.assertEqual(service.retrieve_candidates("alpha")[0].title, "Published by another process")

    def test_invalid_registry_cannot_fall_back_to_an_unexpected_collection(self):
        build_index(self.settings, self.manifest)
        registry_path(self.settings).write_text('{"broken":true}', encoding="utf-8")
        result = RagService(self.settings).ask("alpha")
        self.assertEqual(result.status, "error")

    def test_update_reuses_only_unchanged_file_embeddings(self):
        stable = self.root / "stable.pdf"
        write_pdf(stable, ["Beta stable evidence for the other source."])
        self.manifest.write_text(json.dumps([
            {"path": "guide.pdf", "title": "Changing guide"},
            {"path": "stable.pdf", "title": "Stable guide"},
        ]), encoding="utf-8")
        build_index(self.settings, self.manifest)
        replacement = self.root / "replacement.pdf"
        write_pdf(replacement, ["Alpha new evidence for an updated source."])
        self.manifest.write_text(json.dumps([
            {"path": "replacement.pdf", "title": "Changing guide"},
            {"path": "stable.pdf", "title": "Stable guide"},
        ]), encoding="utf-8")
        self.embedding_factory.return_value.call_sizes.clear()
        build_index(self.settings, self.manifest, rebuild=True)
        self.assertEqual(self.embedding_factory.return_value.call_sizes, [1])
        self.assertEqual(self.collection().metadata["reused_chunks"], 1)
        self.assertEqual(self.collection().metadata["embedded_chunks"], 1)
        self.assertEqual(self.collection().count(), 2)

    def test_full_reembedding_can_be_requested_explicitly(self):
        build_index(self.settings, self.manifest)
        self.embedding_factory.return_value.call_sizes.clear()
        build_index(self.settings, self.manifest, rebuild=True, reuse_embeddings=False)
        self.assertEqual(self.embedding_factory.return_value.call_sizes, [2])
        self.assertEqual(self.collection().metadata["reused_chunks"], 0)

    def test_identical_snapshot_can_reuse_all_vectors_when_republished(self):
        build_index(self.settings, self.manifest)
        self.embedding_factory.return_value.call_sizes.clear()
        build_index(self.settings, self.manifest, rebuild=True)
        self.assertEqual(self.embedding_factory.return_value.call_sizes, [])
        self.assertEqual(self.collection().metadata["reused_chunks"], 2)


if __name__ == "__main__":
    unittest.main()
