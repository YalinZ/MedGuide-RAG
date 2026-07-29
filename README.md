# Medical-Guide-RAG-Assistant / 本地临床指南智能问答系统

这是一个基于 **RAG (Retrieval-Augmented Generation, 检索增强生成)** 架构的本地医学临床指南智能问答系统。项目结合了 **ChromaDB 本地向量数据库**、**本地双语 Embedding 模型 (bge-large-zh-v1.5)** 和 **阿里云百炼平台 Qwen (通义千问) 大语言模型**，通过 **Streamlit** 构建了直观优雅的 Web 交互界面。

本项目的核心目标是解决通用大模型在医学垂直领域的“幻觉”问题，确保 AI 的所有医疗建议都“有据可查、严格基于权威临床指南”。

---

## 📖 背景知识与核心概念

### 1. 什么是 RAG (检索增强生成)？
传统大模型（LLM）的知识来源于预训练数据，存在**时效性滞后**和**垂域知识缺失**的问题。当询问具体疾病的最新临床治疗规范时，大模型极易编造答案（即“幻觉”）。
**RAG (Retrieval-Augmented Generation)** 技术的逻辑是：在回答用户提问前，先从私有知识库（如权威医学指南 PDF）中**检索**出与提问最相关的片段，然后将这些片段作为背景参考资料，与用户的问题一起喂给大模型。大模型在“开卷考试”的模式下进行**生成**，从而保证回答的绝对准确与专业。

### 2. 医疗 RAG 如何“防幻觉”？
医疗场景容错率极低。本项目通过以下两种机制严防幻觉：
*   **知识锚定 (Grounding)**：强制将检索到的权威指南作为上下文融入 Prompt 中。
*   **严厉约束的系统提示词 (System Prompt Engineering)**：在 Prompt 中明确要求：“如果参考资料中没有相关信息，请直接回答‘资料不足，无法解答’，严禁编造。”
*   **低温度系数 (Low Temperature)**：将 API 调用参数 `temperature` 设为 `0.1`，极大降低大模型输出的随机性和创造性，使其仅做客观的知识提炼。

### 3. 向量数据库 (Vector DB) 与语义检索
*   **Embedding (向量化)**：利用深度学习模型（如 `BAAI/bge-large-zh-v1.5`）将解析后的指南文本切片转换为高维稠密数学向量（例如 1024 维）。这些向量能够捕捉词语背后的“语义关联”，而非单纯的字面匹配。
*   **ChromaDB**：一个轻量级、高性能的开源嵌入数据库。我们将计算出的向量存入本地 ChromaDB。当用户提问时，系统会同样将问题向量化，并在 ChromaDB 中运行快速的余弦相似度计算，秒级召回最相关的医学文档切片。

---

## ✨ 核心特性

*   **⚡ 纯本地向量化**：使用 Hugging Face 国内镜像加速，本地运行 `bge-large-zh-v1.5` 模型进行语义嵌入，无数据外泄风险，且零网络调用延迟。
*   **🛡️ 极低幻觉率**：深度定制医学助手 Prompt 模板，无法回答时体面拒绝，保障内容可信度。
*   **📂 多源文档支持**：开箱即用支持多指南 PDF 循环解析、分割与统一建库（已配置高血压和糖尿病指南示例）。
*   **🎨 极简 Web UI**：使用 Streamlit 框架实现响应式聊天界面，完美支持历史对话上下文与打字机流式加载效果。

---

## 🛠️ 项目架构与 RAG 生命周期

项目由 4 个主要 Python 脚本构成，分别对应 RAG 生命周期的不同环节：

```mermaid
graph TD
    A[指南 PDF 文件] -->|data_prep.py / PyMuPDF 提取与切块| B[语义文本切片 Chunks]
    B -->|vector_store.py / BGE-Large-zh 本地向量化| C[(ChromaDB 本地向量库)]
    D[用户在 Web 提问] -->|app.py / query.py 向量化| E[ChromaDB 语义匹配]
    C -->|检索相似度 Top 3| F[召回权威文献上下文]
    F & D -->|组装严谨 Prompt| G[阿里云 Qwen-Turbo 大模型]
    G -->|生成受限回答| H[用户界面输出 AI 医生回答]
```

### 1. 文本预处理与语义分片：`data_prep.py`
*   **环节**：数据准备 (Data Ingestion & Chunking)
*   **功能**：使用 `PyMuPDF` 提取本地临床指南（如 `diabetesguide.pdf`）中的文字，利用 LangChain 的 `RecursiveCharacterTextSplitter` 进行多级递归切片（单分片 500 字，重叠 50 字），确保语义段落不丢失、不碎片化。

### 2. 向量化与本地建库：`vector_store.py`
*   **环节**：索引构建 (Indexing & Storage)
*   **功能**：连接本地持久化数据库 `my_medical_db`，加载 `BAAI/bge-large-zh-v1.5` 嵌入模型，将切片文本转换为高维向量并固化至本地磁盘，建立语义检索索引。

### 3. 数据校验与预览：`peek_db.py`
*   **环节**：质量控制 (QC & Debugging)
*   **功能**：轻量级独立小工具。可快速检索 ChromaDB，预览前 10 条向量数据分片并统计本地知识库的总记录条数。

### 4. 命令行 RAG 检索交互：`query.py`
*   **环节**：检索与回答生成 (Retrieval & Generation)
*   **功能**：非 UI 环境下的纯命令行终端交互工具。可独立接收用户提问，查询 ChromaDB 匹配 Context，调用 `dashscope` 接口获得 Qwen 大模型的解答。

### 5. 交互式 Web 应用：`app.py`
*   **环节**：应用交付 (Application Frontend)
*   **功能**：项目的主入口。基于 Streamlit 框架搭建的网页聊天机器人，包含 Session State 对话历史管理、Loading 状态加载及流式数据回显。

---

## 🚀 快速开始 (Quick Start)

### 第一步：克隆项目与安装依赖

1.  克隆本仓库到您的本地环境：
    ```bash
    git clone https://github.com/YourUsername/MedGuide-RAG.git
    cd MedGuide-RAG
    ```

2.  建议创建并激活 Python 虚拟环境：
    ```bash
    python -m venv .venv
    # Windows 激活命令：
    .venv\Scripts\activate
    # macOS/Linux 激活命令：
    source .venv/bin/activate
    ```

3.  一键安装声明在 `requirements.txt` 中的所有依赖包：
    ```bash
    pip install -r requirements.txt
    ```

### 第二步：准备临床指南与数据源
1.  由于版权保护限制，本仓库不自带临床指南源 PDF 文件（已在 `.gitignore` 中忽略上传）。
2.  请准备您所需要的 PDF 指南，并放置在项目根目录下。
3.  例如，将高血压指南命名为 `hypertensionguide.pdf`，糖尿病指南命名为 `diabetesguide.pdf`，或修改 `vector_store.py` 中的 `pdf_files` 数组为您的自定义文件名。

### 第三步：配置 API Key
本系统调用阿里云百炼平台的通义千问模型。请前往 [阿里云百炼平台](https://bailian.console.aliyun.com/) 申请您的 API Key。
在代码中填写您的 Key（或在后续优化中，于项目根目录下创建 `.env` 文件配置）：
*   打开 `query.py` 与 `app.py`，定位到 `dashscope.api_key` 并替换为您的真实 Key：
    ```python
    dashscope.api_key = "YOUR_DASHSCOPE_API_KEY"
    ```

### 第四步：运行项目

#### 1. 初始化本地向量数据库
运行向量化构建脚本，解析 PDF 并转换向量写入本地 `my_medical_db` 目录：
```bash
python vector_store.py
```
*(首次运行会通过 `hf-mirror.com` 镜像自动下载 `BAAI/bge-large-zh-v1.5` 权重文件，后续再次运行将直接读取本地缓存，实现秒速加载)*

#### 2. (可选) 查看向量库状态
使用预览脚本确认知识块是否正常录入：
```bash
python peek_db.py
```

#### 3. 启动 Streamlit 智能问答系统 Web 页面
在终端执行以下命令启动 Web 界面：
```bash
streamlit run app.py
```
启动成功后，浏览器会自动打开网页（默认地址为 `http://localhost:8501`）。您可以在网页交互框中输入问题，开始与您的“本地医学临床指南大脑”进行严谨的安全对话！

---

## 📂 项目文件结构说明

```text
MedGuide-RAG/
├── .gitignore             # Git 忽略配置文件 (已忽略数据库目录、敏感 API Key 及版权 PDF)
├── requirements.txt       # 项目依赖包声明文件
├── README.md              # 项目中文说明文档 (本文件)
├── evaluation.md          # 核心评测集与人工评测指标定义文档
├── data_prep.py           # 文本数据解析与切块预处理脚本
├── vector_store.py        # 语义向量转换及本地 ChromaDB 写入脚本
├── peek_db.py             # ChromaDB 向量数量及分片内容快捷预览脚本
├── query.py               # 命令行终端 RAG 检索及 Qwen API 对话脚本
├── app.py                 # Streamlit 医疗助手网页聊天室主入口
├── *.pdf                  # [本地放置] 临床指南源文件 (如 hypertensionguide.pdf)
└── my_medical_db/         # [本地生成] ChromaDB 持久化向量数据库存储目录
```

---

## ⚖️ 人工评测体系 (Manual Evaluation)
为了量化评估本系统的回答质量、临床安全性以及防幻觉能力，我们搭建了配套的评测体系。
详见项目根目录下的 [evaluation.md](file:///c:/Users/ASUS/Desktop/MedGuide-RAG/evaluation.md)。其中包含：
*   **🏆 核心评测集 (Golden Dataset)**：预填了事实抽取、跨段落推理、域外拒绝等典型考察维度的基准测试用例。
*   **📊 评分与幻觉判定细则**：提供了 0-5 分医疗场景评分细则，指导团队统计“平均准确分”、“幻觉率”和“拒答合规率”以驱动系统优化。

---

## 🔥 踩坑复盘 (Challenges & Solutions)

在系统的开发与部署过程中，我们总结了以下三个核心技术挑战及相应解决方案：

1. **Hugging Face 连接超时导致 BGE 模型下载失败**
   * **问题挑战**：首次运行向量库构建时，ChromaDB 会从 Hugging Face 官方服务器下载 `BAAI/bge-large-zh-v1.5` 模型权重。由于国内网络环境限制，频繁出现连接超时（Connection Timeout）和握手失败。
   * **解决方案**：在代码入口处注入环境变量，强制切换至国内可靠的镜像站：
     ```python
     import os
     os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
     ```
     从而将下载耗时缩短至分钟级，并实现零丢包成功初始化。

2. **纯文本 PDF 提取导致复杂的医学表格解析错乱**
   * **问题挑战**：传统的纯文本 PDF 提取库（如简单的 PyMuPDF 按字符流读取）在面对临床指南中的诊断流程表、药物推荐对照表时，会使原本二维的结构信息混淆拼凑为一维文本，导致向量库匹配和 LLM 检索推理能力发生严重偏差。
   * **解决方案**：升级文本解析管道。引入基于先进 Deep Learning 的 PDF 版面分析（Layout Analysis）与表格提取技术（如结合 `PaddleOCR` 识别及 `pdfplumber` 获取结构化边框），将指南中的表格单独识别并转换为可保持行列相对关系的 HTML `<table>` 字符串，再合并进入文本切块中，极大提高了表格场景下的问答准确度。

3. **本地 Python 依赖过多导致环境冲突**
   * **问题挑战**：ChromaDB 底层依赖大量的 C++ 编译组件（如 `hnswlib`），而 PaddleOCR 依赖特定版本的 `PaddlePaddle`，导致在本地公共环境（Global Environment）中安装时与其它已有项目发生包版本冲突、甚至是编译失败。
   * **解决方案**：建立轻量级的 Conda 沙盒隔离环境。通过独立的虚拟沙盒环境进行依赖版本对齐，并输出当前专属的 `requirements.txt` 以保障多平台环境的一致性部署：
     ```bash
     conda create -n medguide-rag python=3.10
     conda activate medguide-rag
     pip install -r requirements.txt
     ```

---

## 🚀 未来演进路线 (Future Roadmap)

为了进一步提升本医疗 RAG 助手的实用价值与诊断精确度，我们规划了以下演进路线：

- [ ] **引入 BGE-Reranker 重排序模型**：在 ChromaDB 向量初筛（Retrieve）出候选段落后，引入高精度的重排序（Rerank）模型对 Context 进行二次精细打分，将最相关的有效信息排在 Prompt 的最前列，削减 LLM 的长上下文注意力分散问题。
- [ ] **探索多模态 RAG (Multimodal RAG)**：结合多模态大模型，使系统支持除纯文字指南外的辅助图片输入，例如能够读取、解析和检索医学影像图（X光、CT、超声截图）以及指南中的诊断算法流程图。
- [ ] **接入 LangChain Memory 实现多轮对话记忆**：重构 `app.py` 的底层交互管道，利用 LangChain 的 `ConversationBufferWindowMemory` 机制，在给 Qwen 提交 Prompt 时附加窗口内的多轮历史问答上下文，使用户可以进行连贯的追问与多维度会诊探讨。

---

## 🔒 许可与免责声明
1.  **非临床诊疗建议**：本系统仅作为一个 RAG 技术在医疗垂直领域的落地实践展示。AI 生成的所有回答依赖于后台检索到的指南切片，不能替代专业执业医师的面对面诊断和处方。
2.  **数据版权**：请用户自行准备用于本地建库的 PDF 指南，使用时请遵守相关学术文献或临床指南的版权许可协议。
