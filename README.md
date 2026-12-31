# MedGuide-RAG / 临床指南资料问答

**项目状态：v1.0.0 技术演示已完成。** 本版本交付本地指南检索、带来源引用的问答、可靠索引更新及可重复评测；保留完整实现和验证记录，便于复现与展示。版本范围见 [CHANGELOG](CHANGELOG.md)，自动回归状态见 [GitHub Actions](https://github.com/YalinZ/MedGuide-RAG/actions/workflows/ci.yml)。

一个基于本地 PDF、BGE Embedding、ChromaDB、阿里云百炼 Qwen 和 Streamlit 的 RAG 技术演示。网页和命令行使用同一套配置、检索、拒答与引用校验逻辑。

系统用于查询已导入的指南资料，不能替代执业医师的诊断或处方。RAG、提示词和低温度参数不保证医学准确性，项目尚未完成临床验证，也尚无实测幻觉率报告。

## 当前实现

- 按 PDF 页提取文本，每页内切块（500 字符，重叠 50 字符），保留指南名称、文件名、PDF 页码和文件 SHA-256。
- 使用明确配置为 **cosine** 的本地向量索引，过滤超过距离门槛的候选片段。
- 模型按结论返回结构化引用；程序核对引用编号和逐字摘录，再附上来自入库记录的指南名称与页码。
- 空库、无合格片段、模型判断证据不足，以及引用编号错误、摘录不存在或输出格式不合格时，不展示未经校验的模型回答。
- 模型、密钥、库路径与检索参数统一从环境变量读取。导入 Python 模块不会加载模型、连接数据库或调用 API。
- 网页保留聊天展示记录；当前每次提问独立处理，**没有多轮上下文，也没有流式输出**。
- 内容指纹识别未变化的资料；更新先写入独立快照，通过检查后原子发布活动指针，保留历史版本供回滚。
- 本地紧急语境规则区分否定、知识性提问和当前症状报告；评测命令输出逐题结果与汇总报告。

```mermaid
flowchart LR
    PDF[指南 PDF + 名称清单] --> Pages[逐页解析与切块]
    Pages --> DB[(带来源信息的 cosine 索引)]
    Web[网页] --> Service[共享问答服务]
    CLI[命令行] --> Service
    DB --> Service
    Service --> Gate[距离过滤]
    Gate --> Qwen[模型判断与结构化生成]
    Qwen --> Validate[编号与原文摘录校验]
    Validate --> Result[附引用回答或拒答]
```

## 安装与配置

交付验证环境为 **Windows / Python 3.12**，建议使用 Python 3.12 和独立虚拟环境。仓库提供 Windows/Linux 自动回归工作流；具体远端运行结果以 Actions 页面为准。

```bash
git clone https://github.com/YalinZ/MedGuide-RAG.git
cd MedGuide-RAG
python -m venv .venv
```

Windows PowerShell 激活：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -c constraints-tested.txt
$env:DASHSCOPE_API_KEY = "替换为你的百炼 API Key"
```

macOS / Linux：

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt -c constraints-tested.txt
export DASHSCOPE_API_KEY="替换为你的百炼 API Key"
```

在同一个终端中运行建库和问答命令。密钥不要写入 Python 文件或提交到 Git。**当前不自动读取 `.env` 或 Streamlit secrets**；部署时通过进程环境注入配置。修改环境变量后重启服务。

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `DASHSCOPE_API_KEY` | 无 | 问答必需，建库不需要 |
| `RAG_MODEL` | `qwen-turbo` | 百炼生成模型名称，需有对应调用权限 |
| `RAG_DB_PATH` | `my_medical_db` | 相对路径以项目目录为基准 |
| `RAG_COLLECTION` | `medical_docs_v2` | 逻辑索引名；建库和查询必须一致，实际物理版本由登记文件管理 |
| `RAG_EMBEDDING_MODEL` | `BAAI/bge-large-zh-v1.5` | 修改后必须重新建库 |
| `RAG_TOP_K` | `5` | 召回候选数，整数 1–50；小库自动限制到实际记录数 |
| `RAG_MAX_COSINE_DISTANCE` | `0.35` | 最大允许余弦距离，范围 0–2，越小越严格 |
| `RAG_API_TIMEOUT` | `30` | 单次模型请求超时秒数，必须大于 0 |
| `HF_ENDPOINT` | 由模型库决定 | 可选模型下载镜像，程序不覆盖用户设置 |

例如需要下载镜像时，可在 PowerShell 中设置：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
```

首次加载 Embedding 模型可能需要联网下载；缓存后可本地向量化。[constraints-tested.txt](constraints-tested.txt) 固定本地验证过的关键依赖版本；它不是完整的跨平台传递依赖锁文件。建议按上述命令同时使用依赖清单和版本约束，跨版本升级需要重新验证。

## 准备指南与建立新版索引

PDF 因版权和体积原因不随仓库分发，请自行准备并确认使用权限。编辑 [guides.json](guides.json)：

```json
[
  {"path": "hypertensionguide.pdf", "title": "中国高血压临床实践指南（2022）"},
  {"path": "diabetesguide.pdf", "title": "中国糖尿病防治指南（2024版）"}
]
```

默认名称依据本地示例 PDF 首页填写；如果使用其他文件，请将 `title` 改成实际指南的完整名称及年份，不能仅沿用文件名。系统不会自动核实指南的权威性或版本。`path` 相对于清单所在目录，也支持绝对路径。

```bash
python vector_store.py
python peek_db.py
```

首次建库需要计算全部知识块的向量，BGE-Large 在 CPU 上可能耗时较长；终端会显示逐批进度。后续不变资料可以复用，具体规则见下文。

也可以指定其他清单：

```bash
python vector_store.py --manifest path/to/guides.json
```

**旧版迁移：** 原来的 `medical_docs` 集合没有页码与来源字段，也未明确配置 cosine，不能直接用于新版查询。运行上述建库命令会为逻辑索引 `medical_docs_v2` 创建独立快照（物理名称类似 `medical_docs_v2__版本号`），保留旧集合及原始 PDF。不要仅修改集合名来冒充新版索引。早期已建立的独立 `medical_docs_v2` 集合仍可读取；首次改用快照管理时运行 `--rebuild`。

资料、显示名称、Embedding 模型与切块策略未变化时，重复建库复用当前版本，不重新计算向量。任何一项变化后，普通命令会提示使用以下命令发布新版本：

```bash
python vector_store.py --rebuild
```

`--rebuild` **不删除活动集合**。它先构建新快照、检查记录数及索引配置，然后通过同目录原子替换 JSON 登记文件发布版本。解析、Embedding、写入或发布失败时，现有活动版本继续服务。每次查询读取活动指针，后续查询自动使用新版本；已开始的查询仍可读旧快照。更换环境变量（尤其模型配置）仍需重启应用。

更新时只复用已校验活动版本中同模型、同切块策略且 ID 未变化的向量；已修改文件内的切片会重新计算。历史记录显示 `reused_chunks` 和 `embedded_chunks`。如更换了同名模型的实际权重或需要全面重算，使用 `python vector_store.py --rebuild --no-reuse`。本项目按模型名称标识向量空间，尚未自动固定 Hugging Face 权重提交版本，因此同名权重变化需要主动执行全面重算。

同一逻辑索引使用操作系统文件锁限制为一个写入者；锁随进程退出释放。此机制面向单机本地文件系统，不适用于多机共享盘上的分布式部署。

查看和回滚已发布版本：

```bash
python vector_store.py --list-versions
python vector_store.py --rollback medical_docs_v2__替换为实际版本号
```

回滚前验证目标版本完整且与当前模型兼容，不重新计算向量。移除或替换指南后，新版本只包含清单中的现有资料，不残留旧段落。旧快照不自动清理，因此磁盘占用会增长；写入或发布失败也可能留下不可查询的未发布快照。暂未提供自动清理功能。请将数据库与其 `rag_indexes/` 登记文件一起备份，不要手动改写活动指针。

回滚只恢复索引，不恢复磁盘上的 PDF 文件。请保留对应版本的原始 PDF，并通过历史记录中的来源哈希核对，避免用新文件的页码核查旧版指南。

扫描版 PDF 必须先进行 OCR；当前只处理可提取文本，没有集成 OCR、表格版面还原或跨页段落合并。逐页切块有助于定位证据，但可能拆散跨页信息。

## 使用

网页：

```bash
streamlit run app.py
```

命令行（参数或交互输入均可）：

```bash
python query.py "你需要查询的指南问题"
python query.py
```

两种入口展示相同的回答与引用格式：结论后标记 `[1]`，下方列出指南名称、PDF 页码、文件名及模型引用且通过原文匹配校验的摘录。页码从 1 开始，指 **PDF 阅读器中的页面序号**，不一定等于正文印刷页码。指南名称和页码由程序读取，模型只返回来源编号。

## 证据不足与拒答边界

1. **检索门槛：** 仅使用新版、完整、模型一致的 cosine 索引；空库或没有满足距离门槛的可引用片段时，直接返回“资料不足，无法解答”，不调用生成模型。
2. **回答充分性：** 要求模型检查所有子问题的依据，证据不足、矛盾或缺少关键适用条件时拒答。这一步仍依赖模型判断，不能保证正确识别每个缺口。
3. **引用校验：** 每条结论必须提供有效来源编号和至少 8 个非空白字符的连续原文摘录；匹配时仅忽略空白。任一结论未通过校验，整份回答拒绝展示，不输出部分未经校验的内容。

距离门槛 `0.35` 是**尚未基于本项目评测集校准的初始值**，不是准确率或置信度。应使用可回答/不可回答样本统计误拒答和漏拒答，再调整。不要将旧 L2 索引的距离用于此门槛。

原文匹配只能证明“这段摘录确实存在”，不能证明结论被摘录蕴含、医学建议正确或所有适用条件都被保留。固定 Top-k 也可能遗漏证据，需要继续进行检索和答案评测。格式错误、模型截断或过短摘录也可能导致保守拒答。

数据库不可用、索引不兼容、缺少 Key、网络异常与 API 失败会显示服务/配置错误，而不是伪装成医学层面的“资料不足”。

紧急提示使用本地语境规则：例如“没有胸痛，只想查询指南”和“胸痛的鉴别诊断有哪些”可以继续检索；“我现在胸口疼”会暂停普通问答；“没有胸痛，但现在喘不过气”不会将前半句的否定错误地作用到后半句。明确的当前报告优先于知识性关键词。规则支持有限同义表达，仍可能误拦截或漏检，不能作为临床分诊系统；实现与边界见 [safety.py](safety.py)。

## 数据流与使用边界

- PDF 解析、Embedding 和向量检索在本地完成。
- **用户问题及满足门槛的指南片段会发送至阿里云百炼进行生成**；本项目不是全离线系统。请勿输入患者身份或其他敏感信息，并确认相关资料允许发送至云端。
- 网页聊天记录保存在当前 Streamlit 会话中，仅用于显示；不会作为历史上下文发送给模型。
- 当前没有临床安全认证，也没有证明“零幻觉”或“绝对准确”。输出仅用于资料检索演示，实际医疗决策须由专业人员核查原指南。

## 结构与验证

```text
config.py          共享环境变量配置
CHANGELOG.md       v1.0.0 交付范围与验证记录
constraints-tested.txt 已验证的关键依赖版本
requirements-test.txt 离线回归依赖（不安装真实 Embedding）
.github/workflows/ci.yml Windows/Linux 回归工作流
data_prep.py       逐页 PDF 提取、切块与来源记录
guides.json        指南路径与显示名称清单
vector_store.py    新版 cosine 索引构建
index_registry.py  进程间写锁、活动版本登记与索引校验
rag_service.py     共享检索、生成、拒答和引用校验
safety.py          可解释的中文紧急语境规则
query.py           命令行入口
app.py             Streamlit 展示入口
peek_db.py         查看所配置索引的状态及来源记录
tests/             不调用付费模型的回归测试
evaluate.py        安全规则、检索、回答及人工审核汇总命令
evaluation/       40 条安全规则样本、16 条 RAG 样本、语料哈希与报告
evaluation.md      评测步骤、指标分母及已测/未测边界
```

运行测试：

```bash
python -m unittest discover -s tests -v
```

测试使用模拟模型响应、临时 PDF 和临时索引，不需要 API Key，也不下载 Embedding 权重或修改现有知识库。测试包含更新失败、发布失败、并发写锁、重复建库、热切换、回滚、否定范围与评测分母。

v1.0.0 本地完整回归为 **59 项通过**。仅复现自动回归时，可在另一独立虚拟环境安装 `python -m pip install -r requirements-test.txt -c constraints-tested.txt`；这套轻量依赖使用模拟 Embedding，真实建库和问答仍按前文安装完整运行依赖。工作流为每个平台创建独立虚拟环境，避免运行器预装工具影响项目依赖检查；不需要 PDF、API Key 或模型权重。

运行本地规则和真实检索评测：

```bash
python evaluate.py --suite safety
python evaluate.py --suite rag --mode retrieval
```

第一条不依赖数据库或模型；第二条需要按 `evaluation/corpus.json` 中固定版本的 PDF 建库，只使用本地 Embedding，不调用生成 API。JSON 与同名 Markdown 报告写入 `evaluation/reports/`。16 条 RAG 样本包含 12 条证据定位题和 4 条拒答题；它们是开发样本，尚未经过医学专家审校，不能作为最终临床基准。详细指标、端到端付费评测和人工审核步骤见 [evaluation.md](evaluation.md)。

已执行的 [安全规则基线](evaluation/reports/safety_rules.md) 与 [真实检索基线](evaluation/reports/rag_retrieval.md) 可直接查看。本次检索基线在 Top-k=5、距离门槛 0.35 下，门槛前参考页证据覆盖为 87.5%，门槛后为 37.5%；4 条域外开发题均未通过门槛。这暴露了当前门槛在开发样本上的保守性，仍需独立验证集校准；这些数字不是医学回答准确率。

## 完成范围与可选扩展

v1.0.0 已按以上技术演示范围完成交付。独立医学测试集、专家审核、表格解析、混合检索、重排序和多轮追问属于可选扩展；它们不包含在本版本已实现的功能中。

## 许可与资料版权

本仓库目前未附带代码开源许可证，代码使用许可请与仓库维护者确认。指南 PDF 的版权归各自权利人，仓库仅提供路径配置、版本哈希和评测定位，不分发源 PDF。发布内容不包含本地数据库、备份、虚拟环境和密钥。
