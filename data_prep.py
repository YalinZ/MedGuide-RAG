"""Page-preserving PDF ingestion shared by the indexer and preview command."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

# 修改解析/切块策略时必须更新此版本，确保旧指纹不会误判为“无需更新”。
CHUNKING_VERSION = "pdf-page-v2-500-50"


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict


def chunk_medical_text(text: str) -> list[str]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    return RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],
    ).split_text(text)


def extract_pdf_chunks(pdf_path: Path, guide_title: str) -> list[Chunk]:
    """Keep each chunk on one page. Pages are 1-based PDF viewer page numbers."""
    import fitz

    pdf_path = Path(pdf_path)
    file_hash = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    chunks = []
    with fitz.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            for index, text in enumerate(chunk_medical_text(page.get_text())):
                if not text.strip():
                    continue
                # 内容稳定时 ID 稳定；文件或显示版本改变时，不会沿用旧段落 ID。
                identity = f"{pdf_path.name}:{guide_title}:{file_hash}:{page_number}:{index}:{text}"
                chunks.append(Chunk(
                    id=hashlib.sha256(identity.encode("utf-8")).hexdigest(),
                    text=text,
                    metadata={
                        "guide_title": guide_title,
                        "source": pdf_path.name,
                        "pdf_page": page_number,
                        "file_sha256": file_hash,
                    },
                ))
    if not chunks:
        raise ValueError(f"{pdf_path.name} 没有可提取文本；扫描版 PDF 需先 OCR")
    return chunks


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="预览逐页提取的指南切片（不写数据库）")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--title", help="指南全名和年份；默认使用文件名")
    args = parser.parse_args()
    chunks = extract_pdf_chunks(args.pdf, args.title or args.pdf.stem)
    for chunk in chunks[:3]:
        print(chunk.metadata, chunk.text, sep="\n")
    print(f"共 {len(chunks)} 个知识块")
