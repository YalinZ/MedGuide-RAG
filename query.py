import os
import sys
from http import HTTPStatus
from typing import Optional

# 关键步骤：在所有其他导入语句之前设置环境变量，以使用国内镜像加速模型下载
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import chromadb
from chromadb.utils import embedding_functions
import dashscope

# --- 全局数据库连接与初始化 ---
collection = None
try:
    client = chromadb.PersistentClient(path="./my_medical_db")
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-large-zh-v1.5"
    )
    collection = client.get_collection(name="medical_docs", embedding_function=embedding_func)
except Exception as e:
    print(f"⚠️ 警告：初始化本地 ChromaDB 数据库失败。请确保已运行 `vector_store.py` 建库，且该数据库未在其他进程中被独占打开。报错: {e}")

# 配置您的阿里云百炼 API Key
# 优先从环境变量获取，若无则使用硬编码 Key 占位
dashscope.api_key = os.environ.get("DASHSCOPE_API_KEY", "ssk-xxxx...") 

def medical_rag_query(user_question: str) -> str:
    """
    RAG 智能检索问答核心函数。
    结合本地 ChromaDB 向量匹配检索与阿里云百炼平台的通义千问大语言模型生成专业、安全的解答。

    参数:
        user_question (str): 用户的医学提问文本。

    返回:
        str: 经过临床指南增强的大模型回答，或异常拦截的错误/熔断提示信息。
    """
    # 1. 紧急熔断机制 (Circuit Breaker)
    emergency_keywords = ["自杀", "剧痛", "大出血", "休克", "呼吸困难", "窒息", "昏迷", "心脏骤停", "胸痛"]
    for kw in emergency_keywords:
        if kw in user_question:
            return "🚨 检测到您可能处于紧急情况，请立即拨打 120 或前往最近的急诊科就诊！"

    # 检查数据库是否成功加载
    if collection is None:
        return "❌ 检索服务未就绪：无法连接到本地知识库，请先运行 `vector_store.py` 导入临床指南。"

    # 2. 第一步：在本地数据库中检索相关片段 (Retrieve)
    try:
        results = collection.query(
            query_texts=[user_question],
            n_results=3  # 召回最相关的 3 个段落
        )
        
        # 确保检索结果格式正常且存在召回片段
        if not results or not results.get('documents') or len(results['documents'][0]) == 0:
            return "⚠️ 资料不足，无法解答（本地数据库中未匹配到相关治疗指南数据）。"
            
        # 将召回的段落拼成一段话
        context = "\n".join(results['documents'][0])
    except Exception as e:
        return f"❌ 本地知识库语义检索失败，请检查数据库是否损坏或模型加载错误。报错: {e}"

    # 3. 第二步：组装严格受限的提示词 Prompt (Generate)
    system_prompt = f"""你是一个专业医学助手，请严格基于以下提供的参考资料回答问题。
    如果参考资料中没有相关信息，请直接回答“资料不足，无法解答”，严禁编造。
    
    参考资料：
    {context}
    """
    
    # 4. 第三步：调用阿里云通义千问 API 获取答案
    try:
        response = dashscope.Generation.call(
            model='qwen-turbo',
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': user_question}
            ],
            temperature=0.1  # 设为极低温度系数，严防模型自由发挥
        )
    except Exception as e:
        return f"❌ 调用阿里云百炼大模型平台接口失败，请检查网络连接。错误信息: {e}"
    
    # 5. 校验大模型返回状态
    if response.status_code == HTTPStatus.OK:
        if response.output and response.output.text:
            return response.output.text
        return "❌ 大模型返回内容为空，请重新提问。"
    else:
        return f"❌ 大模型服务响应错误，状态码 {response.status_code}: {response.message}"

# --- 命令行交互测试入口 ---
if __name__ == '__main__':
    # 检查 API Key 是否未配置
    if dashscope.api_key == "ssk-xxxx..." or not dashscope.api_key:
        print("⚠️ 提醒：您尚未配置有效的百炼 API Key！请通过设置 `DASHSCOPE_API_KEY` 环境变量或在代码中修改配置。")
        
    question = input("请输入您的问题（例如：孕妇高血压应该首选什么降压药？）：")
    answer = medical_rag_query(question)
    print("\n🏥 AI 医生的回答：\n", answer)