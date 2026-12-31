"""Shared environment-based configuration; imports have no side effects."""

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
INDEX_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class Settings:
    # repr=False 防止调试输出 Settings 时将真实密钥带入日志或评测报告。
    api_key: str = field(default="", repr=False)
    model: str = "qwen-turbo"
    db_path: Path = PROJECT_ROOT / "my_medical_db"
    collection_name: str = "medical_docs_v2"
    embedding_model: str = "BAAI/bge-large-zh-v1.5"
    top_k: int = 5
    max_cosine_distance: float = 0.35
    api_timeout: float = 30.0

    def __post_init__(self):
        if not 1 <= self.top_k <= 50:
            raise ValueError("RAG_TOP_K 必须是 1–50 的整数")
        if not math.isfinite(self.max_cosine_distance) or not 0 <= self.max_cosine_distance <= 2:
            raise ValueError("RAG_MAX_COSINE_DISTANCE 必须在 0–2 之间")
        if not math.isfinite(self.api_timeout) or self.api_timeout <= 0:
            raise ValueError("RAG_API_TIMEOUT 必须大于 0")
        if not all((self.model.strip(), self.collection_name.strip(), self.embedding_model.strip())):
            raise ValueError("模型名和集合名不能为空")

    @classmethod
    def from_env(cls):
        """Resolve relative DB paths against the project, not the shell cwd."""
        path = Path(os.environ.get("RAG_DB_PATH", "my_medical_db")).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        try:
            return cls(
                api_key=os.environ.get("DASHSCOPE_API_KEY", "").strip(),
                model=os.environ.get("RAG_MODEL", "qwen-turbo"),
                db_path=path.resolve(),
                collection_name=os.environ.get("RAG_COLLECTION", "medical_docs_v2"),
                embedding_model=os.environ.get("RAG_EMBEDDING_MODEL", "BAAI/bge-large-zh-v1.5"),
                top_k=int(os.environ.get("RAG_TOP_K", "5")),
                max_cosine_distance=float(os.environ.get("RAG_MAX_COSINE_DISTANCE", "0.35")),
                api_timeout=float(os.environ.get("RAG_API_TIMEOUT", "30")),
            )
        except ValueError as exc:
            raise ValueError("RAG 环境变量配置无效，请检查 README 中的取值范围") from exc
