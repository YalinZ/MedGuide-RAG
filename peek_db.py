"""Inspect the configured collection without loading an embedding model."""

from config import Settings
from index_registry import active_collection_name


def main():
    import chromadb

    settings = Settings.from_env()
    try:
        client = chromadb.PersistentClient(path=str(settings.db_path))
        name = active_collection_name(settings)
        collection = client.get_collection(name, embedding_function=None)
        print(f"逻辑索引：{settings.collection_name}；活动集合：{name}；记录数：{collection.count()}")
        print("索引配置：", collection.metadata)
        preview = collection.peek(limit=10)
        for text, metadata in zip(preview["documents"], preview["metadatas"]):
            print(metadata, text, sep="\n")
    except Exception as exc:
        print(f"读取失败：{exc}。请先运行 python vector_store.py。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
