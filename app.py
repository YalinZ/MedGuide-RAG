import os
# 必须放在最前面：配置国内镜像
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
import dashscope
from http import HTTPStatus

st.set_page_config(page_title="临床指南 RAG 助手", page_icon="🏥")

# ==========================================
# 1. 基础配置与初始化
# ==========================================
# ⚠️ 请确保这里填入你真实申请的阿里云百炼 API Key
dashscope.api_key = "ssk-xxxx..." 

# 使用 Streamlit 的缓存机制加载数据库
@st.cache_resource
def init_db():
    client = chromadb.PersistentClient(path="./my_medical_db")
    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-large-zh-v1.5"
    )
    collection = client.get_collection(name="medical_docs", embedding_function=embedding_func)
    return collection

collection = init_db()

# ==========================================
# 2. 核心 RAG 逻辑 
# ==========================================
def medical_rag_query(user_question):
    # 1. 紧急熔断机制 (Circuit Breaker)
    emergency_keywords = ["自杀", "剧痛", "大出血", "休克", "呼吸困难", "窒息", "昏迷", "心脏骤停", "胸痛"]
    for kw in emergency_keywords:
        if kw in user_question:
            return ":red[**🚨 检测到您可能处于紧急情况，请立即拨打 120 或前往最近的急诊科就诊！**]"

    # 2. 【检索匹配 (Retrieve)】
    # 将用户问题向量化，前往 ChromaDB 计算余弦相似度，找出最匹配的前 3 个段落
    results = collection.query(
        query_texts=[user_question],
        n_results=3
    )
    
    # 提取检索到的参考资料片段
    context = "\n\n".join(results['documents'][0])
    
    # 【Prompt 组装与生成 (Generate)】
    # 设定系统提示词，并将检索到的段落作为外挂参考资料塞进 Prompt
    system_prompt = f"""你是一个专业医生，请严格基于以下提供的参考资料回答问题。
    如果参考资料中没有相关信息，请直接回答“资料不足，无法解答”，严禁自己编造。
    
    参考资料：
    {context}
    """
    
    # 调用 Qwen 大模型 API 获取严谨的医学回答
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
        return f"AI 调用失败，请检查 API Key 或网络: {response.message}"

# ==========================================
# 3. 极简 UI 包装与部署 
# ==========================================
# 侧边栏免责声明与合规提示
with st.sidebar:
    st.markdown("### 🏥 医疗安全与合规")
    st.warning("⚠️ 免责声明：本系统仅供医学交流参考，不作为最终诊断和临床用药依据。如有不适请及时就医。")

st.title("🏥 专属医疗 RAG 助手")
st.markdown("基于《临床诊疗指南》构建的智能问答系统 (本地知识库 + Qwen 驱动)")

# 初始化网页的聊天历史记录
if "messages" not in st.session_state:
    st.session_state.messages = []

# 在页面上渲染之前的对话历史
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 接收用户在网页底部的输入框提问
if prompt := st.chat_input("请输入您的医学问题（例如：孕妇高血压首选什么药？）"):
    
    # 将用户的提问显示在界面上并存入历史
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # 显示 AI 的思考状态并调用大模型
    with st.chat_message("assistant"):
        with st.spinner('正在检索权威指南并生成回答...'):
            answer = medical_rag_query(prompt)
            st.markdown(answer)
            
    # 将 AI 回答存入历史记录
    st.session_state.messages.append({"role": "assistant", "content": answer})