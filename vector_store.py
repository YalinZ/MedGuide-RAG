import os
import sys
from typing import List

# 1. 确保国内镜像加速开启
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import chromadb
from chromadb.utils import embedding_functions
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- 第一部分：解析与切片 ---
def extract_text_from_pdf(pdf_path: str) -> str:
    """
    从指定的 PDF 文件中提取所有文本内容。

    参数:
        pdf_path (str): PDF 文件的本地路径。

    返回:
        str: 提取出的全部文本文档内容。
        
    异常:
        RuntimeError: 当 PDF 打开或读取失败时抛出。
    """
    try:
        doc = fitz.open(pdf_path)
        text = "".join([page.get_text() for page in doc])
        return text
    except Exception as e:
        raise RuntimeError(f"解析 PDF 文件 '{pdf_path}' 失败: {str(e)}")

def chunk_medical_text(text: str) -> List[str]:
    """
    对输入的医学文本进行语义切块处理，以便进行向量化和检索。

    参数:
        text (str): 待切分的原始文本文档。

    返回:
        List[str]: 切分后的语义文本块列表。
        
    异常:
        RuntimeError: 当文本分片器执行失败时抛出。
    """
    try:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50,
            separators=["\n\n", "\n", "。", "！", "？", "，", " "]
        )
        return text_splitter.split_text(text)
    except Exception as e:
        raise RuntimeError(f"文本切块分割失败: {str(e)}")

def main() -> None:
    """
    项目初始化主逻辑：解析本地临床指南 PDF 文件，执行文本切块，并存入本地 ChromaDB 向量数据库。
    """
    pdf_files: List[str] = ["hypertensionguide.pdf", "diabetesguide.pdf"]
    real_medical_chunks: List[str] = []

    print("正在解析真实的 PDF 指南并进行语义切片...")
    for file in pdf_files:
        try:
            text = extract_text_from_pdf(file)
            chunks = chunk_medical_text(text)
            real_medical_chunks.extend(chunks)
            print(f"✅ 成功从 {file} 切分出 {len(chunks)} 个知识块")
        except Exception as e:
            print(f"❌ 读取/切分 {file} 失败，请检查文件是否存在及格式。报错: {e}")

    if len(real_medical_chunks) > 0:
        print(f"\n准备将总计 {len(real_medical_chunks)} 个真实知识块向量化...")
        
        # 1. 尝试连接 ChromaDB 向量数据库
        try:
            client = chromadb.PersistentClient(path="./my_medical_db")
        except Exception as e:
            print(f"❌ 无法连接至本地 ChromaDB 数据库，请检查读写权限或是否被其他程序占用。报错: {e}")
            sys.exit(1)
            
        # 2. 尝试加载本地/缓存的向量嵌入模型
        try:
            embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name="BAAI/bge-large-zh-v1.5"
            )
            collection = client.get_or_create_collection(
                name="medical_docs",
                embedding_function=embedding_func
            )
        except Exception as e:
            print(f"❌ 向量嵌入模型加载或 Collection 初始化失败。报错: {e}")
            sys.exit(1)
        
        # 3. 生成 ID 并批量推入向量数据库
        ids = [f"real_doc_{i}" for i in range(len(real_medical_chunks))]
        
        try:
            print("🧠 正在进行高维向量转换并写入硬盘（这可能需要 1-3 分钟，请耐心等待）...")
            collection.add(documents=real_medical_chunks, ids=ids)
            print("🎉 恭喜！真实的“本地医学大脑”已构建完毕！")
        except Exception as e:
            print(f"❌ 数据向量化并持久化写入数据库失败。报错: {e}")
            sys.exit(1)
    else:
        print("没有提取到任何有效文本，请检查 PDF 指南文件内容。")

if __name__ == '__main__':
    main()