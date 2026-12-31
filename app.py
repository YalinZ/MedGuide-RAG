"""Streamlit presentation only; uses exactly the same query function as the CLI."""

import streamlit as st

from rag_service import medical_rag_query

st.set_page_config(page_title="临床指南 RAG 助手", page_icon="🏥")

with st.sidebar:
    st.markdown("### 使用说明")
    st.warning("仅供指南资料查询和技术演示，不作为诊断、处方或临床用药依据。")
    st.caption("问题与召回的指南原文会发送至阿里云百炼，请勿输入患者身份信息。")
    st.caption("聊天记录仅用于展示，当前每次提问独立检索，不支持多轮指代。")

st.title("🏥 临床指南 RAG 助手")
st.caption("本地检索 + Qwen 生成；回答附指南名称、PDF 页码与原文摘录。")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("请输入需要查询的指南问题"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("正在检索指南并核对引用..."):
            answer = medical_rag_query(prompt)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
