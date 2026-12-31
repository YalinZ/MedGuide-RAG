"""索引版本登记：以一个原子替换的 JSON 文件指向当前可查询的完整集合。

Chroma 不提供跨集合事务，因此不能在原集合上边删边写。本模块只负责发布指针，
数据始终写入新的物理集合；旧集合不删除，已经开始的查询可以继续完成。
"""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from config import INDEX_SCHEMA_VERSION, Settings


def registry_path(settings: Settings) -> Path:
    # 逻辑集合名可能包含特殊字符；哈希只用于稳定命名，避免将它解释为文件路径。
    key = hashlib.sha256(settings.collection_name.encode("utf-8")).hexdigest()[:24]
    return settings.db_path / "rag_indexes" / f"{key}.json"


def read_registry(settings: Settings) -> dict | None:
    path = registry_path(settings)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or (
        data.get("registry_version") != 1
        or data.get("logical_name") != settings.collection_name
        or not isinstance(data.get("history"), list)
        or not isinstance(data.get("active"), str)
    ):
        raise ValueError("索引版本登记文件格式无效，请恢复备份；不能自动退回旧库")
    names = [item.get("name") for item in data["history"] if isinstance(item, dict)]
    if len(names) != len(data["history"]) or len(set(names)) != len(names) or data["active"] not in names:
        raise ValueError("索引版本登记文件包含无效的活动版本")
    return data


def active_collection_name(settings: Settings) -> str:
    registry = read_registry(settings)
    # 兼容早期格式生成的独立 v2 集合。登记文件一旦存在，损坏时必须报错，
    # 不能悄悄回退，以免用户查询到意外过时的指南。
    return registry["active"] if registry else settings.collection_name


def publish_registry(settings: Settings, data: dict) -> None:
    """同目录写临时文件并 fsync，最后 os.replace；读者只会看到旧版或新版。"""
    path = registry_path(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


@contextmanager
def index_writer_lock(settings: Settings):
    """本地进程间的非阻塞写锁；进程崩溃时由操作系统释放，不留下死锁标记。

    锁文件本身不删除，避免等待者锁住旧文件、新进程却锁住新文件的竞争条件。
    这里只支持同机文件系统，不把本地文件锁当作分布式锁。
    """
    path = registry_path(settings).with_suffix(".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("同一逻辑索引已有更新任务，请等待其完成") from exc
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def validate_collection(collection, settings: Settings) -> None:
    """同时检查标记和实际距离配置，防止将旧 L2 距离套用到 cosine 门槛。"""
    metadata = collection.metadata or {}
    configuration = collection.configuration or {}
    if (
        metadata.get("schema_version") != INDEX_SCHEMA_VERSION
        or metadata.get("distance_metric") != "cosine"
        or (configuration.get("hnsw") or {}).get("space") != "cosine"
        or metadata.get("embedding_model") != settings.embedding_model
        or metadata.get("index_status") != "ready"
    ):
        raise ValueError("索引版本、模型、距离配置或完成状态不匹配")
