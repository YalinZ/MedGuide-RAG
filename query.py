import os
# 关键步骤：在所有其他导入语句之前设置环境变量
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


import chromadb
from chromadb.utils import embedding_functions
import dashscope
from http import HTTPStatus

# 1. 初始化 ChromaDB 连接
client = chromadb.PersistentClient(path="./my_medical_db")
embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-large-zh-v1.5"
)
collection = client.get_collection(name="medical_docs", embedding_function=embedding_func)

# 2. 配置你的阿里云百炼 API Key
dashscope.api_key = "ssk-xxxx..." # 填入你的 API Key

def medical_rag_query(user_question):
    # 第一步：在本地数据库中检索相关片段 (Retrieve)
    results = collection.query(
        query_texts=[user_question],
        n_results=3  # 召回最相关的 3 个段落
    )
    
    # 将召回的段落拼成一段话
    context = "\n".join(results['documents'][0])
    
    # 第二步：组装 Prompt (Generate)
    system_prompt = f"""你是一个专业医学助手，请严格基于以下提供的参考资料回答问题。
    如果参考资料中没有相关信息，请直接回答“资料不足，无法解答”，严禁编造。
    
    参考资料：
    {context}
    """
    
    # 第三步：调用 Qwen API 获取答案
    response = dashscope.Generation.call(
        model='qwen-turbo',
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_question}
        ],
        temperature=0.1
    )
    
    if response.status_code == HTTPStatus.OK:
        return response.output.text
    else:
        return f"调用失败: {response.message}"

# --- 运行测试 ---
if __name__ == '__main__':
    question = input("请输入您的问题（例如：孕妇高血压应该首选什么降压药？）：")
    answer = medical_rag_query(question)
    print("\n🏥 AI 医生的回答：\n", answer)