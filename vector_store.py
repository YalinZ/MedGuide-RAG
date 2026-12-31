"""Build a versioned cosine index with source metadata; retain the legacy collection."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from config import INDEX_SCHEMA_VERSION, PROJECT_ROOT, Settings
from data_prep import CHUNKING_VERSION, extract_pdf_chunks
from index_registry import index_writer_lock, publish_registry, read_registry, validate_collection


def load_guides(manifest: Path) -> list[tuple[Path, str]]:
    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("指南清单必须是非空 JSON 数组")
    guides = []
    for entry in entries:
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(key), str) and entry[key].strip() for key in ("path", "title")
        ):
            raise ValueError("每条指南必须提供非空 path 和 title")
        path = Path(entry["path"])
        guides.append(((manifest.parent / path).resolve(), entry["title"].strip()))
    if len({path for path, _ in guides}) != len(guides):
        raise ValueError("指南清单包含重复文件")
    return guides


def _fingerprint(settings: Settings, guides: list[tuple[Path, str]]) -> tuple[str, list[dict]]:
    """文件内容、指南名、模型和切块策略共同决定一个可重现的版本。"""
    sources = [
        {"source": path.name, "title": title, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path, title in guides
    ]
    payload = {
        "schema": INDEX_SCHEMA_VERSION, "chunking": CHUNKING_VERSION,
        "embedding_model": settings.embedding_model,
        "sources": sorted(sources, key=lambda item: (item["source"], item["title"], item["sha256"])),
    }
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    return digest, sources


def build_index(settings: Settings, manifest: Path, rebuild: bool = False, reuse_embeddings: bool = True) -> int:
    """构建完整快照后发布；失败、重复执行和删除文档都不会污染活动集合。"""
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    with index_writer_lock(settings):
        guides = load_guides(manifest)
        fingerprint, sources = _fingerprint(settings, guides)
        client = chromadb.PersistentClient(path=str(settings.db_path))
        registry = read_registry(settings)
        names = [item if isinstance(item, str) else item.name for item in client.list_collections()]
        active_name = registry["active"] if registry else settings.collection_name
        history = registry["history"] if registry else []
        reusable = None
        if active_name in names:
            active = client.get_collection(active_name, embedding_function=None)
            if not rebuild and (active.metadata or {}).get("fingerprint") == fingerprint:
                validate_collection(active, settings)
                if active.count() != active.metadata.get("chunk_count"):
                    raise ValueError("活动索引记录数异常，请修复或使用 --rebuild 重建")
                print("资料和配置未变化，复用当前索引。")
                return active.count()
            if not rebuild:
                raise ValueError("资料已变化或已有旧版集合，请使用 --rebuild 发布新版本（保留当前版本）")
            # 为早期没有登记文件的 v2 集合保留回滚入口。
            if not registry:
                try:
                    validate_collection(active, settings)
                except ValueError:
                    # 失败或不兼容的旧集合保留在磁盘，但不能登记为可回滚版本。
                    history = []
                else:
                    history = [{"name": active_name, "chunk_count": active.count(), "fingerprint": "legacy-v2"}]
            if reuse_embeddings and (active.metadata or {}).get("chunking_version") == CHUNKING_VERSION:
                try:
                    validate_collection(active, settings)
                except ValueError:
                    pass  # 模型或切块配置不兼容时必须重新计算，不能混用向量空间。
                else:
                    reusable = active
        elif registry:
            raise ValueError("登记的活动集合不存在，请恢复数据或回滚，不自动覆盖登记记录")

        chunks = []
        for (path, title), source in zip(guides, sources):
            extracted = extract_pdf_chunks(path, title)
            if any(chunk.metadata["file_sha256"] != source["sha256"] for chunk in extracted):
                raise ValueError("解析期间 PDF 发生变化，请重新执行")
            chunks.extend(extracted)
            print(f"{title}：{len(extracted)} 个逐页知识块")
        if _fingerprint(settings, guides)[0] != fingerprint:
            raise ValueError("解析期间资料发生变化，请重新执行")
        if len({chunk.id for chunk in chunks}) != len(chunks):
            raise ValueError("资料清单产生重复文档身份，请检查同名同内容的指南")
        embedding = SentenceTransformerEmbeddingFunction(model_name=settings.embedding_model)
        # 物理集合使用独立名称。此后即使模型计算、写入或发布失败，也不删除旧版本。
        name = f"{settings.collection_name[:100]}__{uuid4().hex[:16]}"
        metadata = {
            "distance_metric": "cosine", "schema_version": INDEX_SCHEMA_VERSION,
            "embedding_model": settings.embedding_model, "index_status": "building",
            "fingerprint": fingerprint, "chunk_count": len(chunks),
            "chunking_version": CHUNKING_VERSION,
            "sources_json": json.dumps(sources, ensure_ascii=False, sort_keys=True),
        }
        collection = client.create_collection(
            name=name, embedding_function=embedding, metadata=metadata,
            configuration={"hnsw": {"space": "cosine"}},
        )
        reused_count = 0
        for offset in range(0, len(chunks), 64):
            # 限定每批记录数，控制大模型 Embedding 的峰值内存；失败时仍不发布。
            batch = chunks[offset:offset + 64]
            cached = {}
            if reusable is not None:
                previous = reusable.get(ids=[chunk.id for chunk in batch], include=["embeddings"])
                vectors = previous.get("embeddings")
                if vectors is not None:
                    cached = dict(zip(previous["ids"], vectors))
            # ID 包含文件哈希、标题、页码和切片内容；仅复制同模型/同策略/同 ID 的向量。
            # 仍然写入新集合，因此复用不影响快照隔离，也不会把删除的指南带入新版本。
            reused = [chunk for chunk in batch if chunk.id in cached]
            missing = [chunk for chunk in batch if chunk.id not in cached]
            if reused:
                collection.add(
                    ids=[chunk.id for chunk in reused], documents=[chunk.text for chunk in reused],
                    metadatas=[chunk.metadata for chunk in reused],
                    embeddings=[cached[chunk.id] for chunk in reused],
                )
                reused_count += len(reused)
            if missing:
                collection.add(
                    ids=[chunk.id for chunk in missing], documents=[chunk.text for chunk in missing],
                    metadatas=[chunk.metadata for chunk in missing],
                )
            print(f"向量写入进度：{min(offset + 64, len(chunks))}/{len(chunks)}", flush=True)
        if collection.count() != len(chunks):
            raise ValueError("新索引记录数校验失败，未发布")
        collection.modify(metadata={**metadata, "index_status": "ready", "reused_chunks": reused_count,
                                    "embedded_chunks": len(chunks) - reused_count})
        validate_collection(collection, settings)
        record = {
            "name": name, "fingerprint": fingerprint, "chunk_count": len(chunks),
            "embedding_model": settings.embedding_model, "sources": sources,
            "reused_chunks": reused_count, "embedded_chunks": len(chunks) - reused_count,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        publish_registry(settings, {
            "registry_version": 1, "logical_name": settings.collection_name,
            "active": name, "history": [*history, record],
        })
        print(f"已发布版本：{name}")
        return len(chunks)


def rollback_index(settings: Settings, version: str) -> None:
    """只允许切换到登记过、完整且与当前模型兼容的版本；回滚不写向量。"""
    import chromadb

    with index_writer_lock(settings):
        registry = read_registry(settings)
        record = next((item for item in registry["history"] if item["name"] == version), None) if registry else None
        if record is None:
            raise ValueError("找不到登记版本，请先使用 --list-versions")
        client = chromadb.PersistentClient(path=str(settings.db_path))
        collection = client.get_collection(version, embedding_function=None)
        validate_collection(collection, settings)
        if collection.count() != record["chunk_count"]:
            raise ValueError("回滚目标记录数不一致，拒绝切换")
        publish_registry(settings, {**registry, "active": version})


def main() -> int:
    parser = argparse.ArgumentParser(description="建立带指南名称和 PDF 页码的 cosine 索引")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "guides.json")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--rebuild", action="store_true", help="构建并发布新快照，保留旧版本")
    action.add_argument("--list-versions", action="store_true", help="显示活动版本和历史版本")
    action.add_argument("--rollback", metavar="VERSION", help="切换到已登记的完整版本")
    parser.add_argument("--no-reuse", action="store_true", help="配合 --rebuild 强制重新计算所有向量")
    args = parser.parse_args()
    try:
        settings = Settings.from_env()
        if args.no_reuse and not args.rebuild:
            raise ValueError("--no-reuse 必须配合 --rebuild，避免未变化资料被直接复用整个版本")
        if args.list_versions:
            print(json.dumps(read_registry(settings), ensure_ascii=False, indent=2))
            return 0
        if args.rollback:
            rollback_index(settings, args.rollback)
            print(f"已回滚到：{args.rollback}")
            return 0
        count = build_index(settings, args.manifest.resolve(), args.rebuild, reuse_embeddings=not args.no_reuse)
    except Exception as exc:
        print(f"建库失败：{exc}")
        return 1
    print(f"建库完成：{count} 个知识块。后续查询自动读取活动版本；修改环境配置仍需重启服务。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
