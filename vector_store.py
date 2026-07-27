import os
# 1. 确保国内镜像加速开启
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import chromadb
from chromadb.utils import embedding_functions
import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- 第一部分：解析与切片 (从 data_prep.py 搬过来) ---
def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    return "".join([page.get_text() for page in doc])

def chunk_medical_text(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50,
        separators=["\n\n", "\n", "。", "！", "？", "，", " "]
    )
    return text_splitter.split_text(text)

# --- 第二部分：读取你真实的指南 PDF ---
pdf_files = ["hypertensionguide.pdf", "diabetesguide.pdf"]
real_medical_chunks = []

print("正在解析真实的 PDF 指南并进行语义切片...")
for file in pdf_files:
    try:
        text = extract_text_from_pdf(file)
        chunks = chunk_medical_text(text)
        real_medical_chunks.extend(chunks)
        print(f"✅ 成功从 {file} 切分出 {len(chunks)} 个知识块")
    except Exception as e:
        print(f"❌ 读取 {file} 失败，请检查文件名。报错: {e}")

# --- 第三部分：向量化并存入 ChromaDB ---
if len(real_medical_chunks) > 0:
    print(f"\n准备将总计 {len(real_medical_chunks)} 个真实知识块向量化...")
    
    # 连接数据库
    client = chromadb.PersistentClient(path="./my_medical_db")
    
    # 加载 bge-large-zh 模型 (既然你之前下好了，这次会秒速加载，无需联网下载)
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-large-zh-v1.5"
    )
    
    # 获取数据库表
    collection = client.get_or_create_collection(
        name="medical_docs",
        embedding_function=embedding_func
    )
    
    # 给这 1264 个真实的块生成 ID 并存入
    ids = [f"real_doc_{i}" for i in range(len(real_medical_chunks))]
    
    print("🧠 正在进行高维向量转换并写入硬盘（这可能需要 1-3 分钟，请耐心等待）...")
    collection.add(documents=real_medical_chunks, ids=ids)
    
    print("🎉 恭喜！真实的“本地医学大脑”已构建完毕！")
else:
    print("没有提取到任何文本，请检查 PDF 文件。")
    