import fitz  # 导入 PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
# 1. 解析函数（保持不变）
def extract_text_from_pdf(pdf_path):
    print(f"正在读取 PDF: {pdf_path}...")
    doc = fitz.open(pdf_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text

# 2. 切块函数（保持不变）
def chunk_medical_text(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
        separators=["\n\n", "\n", "。", "！", "？", "，", " "]
    )
    return text_splitter.split_text(text)

# 3. 新增：支持多文件循环处理
if __name__ == '__main__':
    # 在这里列出你所有 PDF 的文件名
    pdf_files = [r".\hypertensionguide.pdf", 
                 r".\diabetesguide.pdf"]
    all_chunks = []
    
    for file in pdf_files:
        try:
            # 提取并切块
            raw_text = extract_text_from_pdf(file)
            chunks = chunk_medical_text(raw_text)
            all_chunks.extend(chunks) # 将新切好的块合并到总列表中
            print(f"✅ {file} 处理完毕，共切出 {len(chunks)} 个块。")
        except Exception as e:
            print(f"❌ 处理文件 {file} 时出错: {e}")
            
    print(f"\n总计：所有文件共切出 {len(all_chunks)} 个医学知识块。")