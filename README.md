# RAG 知识库问答系统

一套面向中文文档场景的 **RAG（检索增强生成）智能问答系统**：登录后把 PDF / DOCX / TXT / Markdown 放进不同知识库，提问时通过「向量 + BM25 混合检索 → 融合 → LLM 精排 → 过滤」流水线召回高相关片段，由大模型基于检索结果**带章节和版本引用作答**。

- **登录和库内角色**：账号密码登录，可注册、找回密码。每个知识库有自己的角色，勾选记在角色上，人放进角色。
- **文档会改版**：同名再上传是新版本。普通提问只用当前版本。两个版本可以对照，一次提问的召回和移交可以复盘。
- **Agent 化问答**：检索封装为 `rag_retrieve` 工具。采购模拟工具只留在旧的 Gradio，当前 HTTP 接口不注册它们。
- **多会话记忆**：PostgreSQL 中的会话、摘要和最近原文，支持新建 / 切换 / 置顶 / 重命名 / 删除会话。
- **当前入口**：FastAPI、入库 worker、Vue 3 页面。Gradio 文件还在，但不再是主入口。

---

## 功能特性

| 能力 | 说明 |
|---|---|
| 登录 | 账号和密码。可注册、找回密码。未登录不能使用知识库，退出后当前令牌失效 |
| 知识库与角色 | 每个库有「管理员」和「只读」。权限记在角色上，人放进角色。按钮和接口用同一组权限 |
| 文档入库 | PDF / DOCX / TXT / Markdown 自动加载、切分、向量化。同名再上传是新版本，可删除、打标签、重试失败任务 |
| 版本对比 | 同一文档两个已入库版本对照差异，可以保存。对话里的对照不会自动写进已保存 |
| 混合检索 | 向量语义召回 ∥ BM25 词法召回双路并行，RRF / 加权融合 |
| LLM 精排 | 用打分 LLM 逐条判定候选"能否回答问题"（0-10 分 + 理由），替代 cross-encoder |
| 精筛上下文 | 分数阈值 + Token 预算双保险，只喂给模型少而准的片段 |
| 来源标注 | 回答末尾附「参考来源」，写到文件、版本和章节；表格块再写页 |
| 防幻觉 | 仅依据检索结果作答；检索无果返回 `not_found`，模型诚实回答"无法回答" |
| 多会话记忆 | 上下文自动压缩为摘要并归档原文，长对话不丢早期信息、不撑爆上下文 |
| 复盘 | 一次提问的召回、精排、丢掉的块和角色移交。对话页只留「查看复盘」 |
| Agent 工具 | 采购模拟只留在旧的 Gradio。当前页面没有询价、订单、审批 |
| 流式输出 | 打字机效果，全流程流式 + 断流自动回退 |

## 系统架构

### 问答链路

```
登录后提问（Vue / HTTP）
      │
      ▼
┌──────────────────────────── 多会话记忆 (PostgreSQL) ──────────────────────────────┐
│  get_context_messages(sid)  →  历史摘要(system) + 最近 N 条原文                    │
└───────────────────────────────┬───────────────────────────────────────────────────┘
                                ▼
┌──────────────────────── LangChain Agent（create_agent）─────────────────────────┐
│  系统提示词：采购助手人设 + 工具使用规则 + 记忆/知识边界护栏                       │
│  rag_retrieve 工具。HTTP 接口不注册采购模拟工具。Gradio 旧入口仍保留它们。          │
└────────────────────────────┼─────────────────────────────────────────────────────┘
                             ▼
┌──────────────────── Retriever → Pipeline 检索流水线 ────────────────────────────┐
│  召回 K=20：向量(余弦) ∥ BM25 ──► 融合(weighted/RRF) ──► 元数据白名单 ──► top10   │
│  精排：LLM Reranker 0-10 打分 + 理由（失败整批 0 分保序，链路不中断）              │
│  过滤：min_score=0.7 ─► Token 预算 1200 ─► (清空则兜底 top3) ─► 上下文 K=3        │
└──────────────────────────────────────────────────────────────────────────────────┘
                             │
                             ▼
             format_context：片段编号 + 来源 + 章节标注 → LLM 作答 → 答案 + 参考来源
```

### 入库链路

```
上传文件 → 对象存储 data/objects/
  → 入库任务排队，worker 取出后处理
  → DocumentLoader    按扩展名加载 PDF / DOCX / TXT / Markdown，UTF-8 失败自动 GBK 重读
  → TextSplitter      中文标题感知两级切分：
                       ① 按标题行切节（识别 第X章 / 一、 / 1.2.3 / (一) 四类编号，
                          状态机维护 chapter/section 层级元数据）
                       ② 节内按中文句读递归切分（。；！？ 优先级，标点粘块尾，
                          chunk_size=500 / overlap=50）
  → EmbeddingModel    向量化（本地模型 / OpenAI 兼容 API 双模式，懒加载）
  → PostgreSQL        pgvector 保存片段；BM25 词表写在同一库，按知识库检索
```

### 记忆与知识边界（设计不变量）

- **记忆**（PostgreSQL 里的会话、摘要和最近原文）= 对话历史，按会话存取，注入 Agent 帮助理解上下文；
- **文档知识** = 只能通过 `rag_retrieve` 工具调用获取，**永不混入对话历史**——结构性防止"模型把闲聊当事实"。

## 项目结构

```
rag-qa-system/
├── api_app.py              # HTTP API（当前入口之一，端口 8000）
├── web/                    # Vue 3：登录、知识库、文档、对比、对话、复盘、权限（端口 5173）
├── app.py                  # 保留的 Gradio，不再是主入口（端口 7860）
├── config.py               # 全局配置（模型、切分、三层检索参数集中管理）
├── docker-compose.yml      # 只启动 PostgreSQL（pgvector）
├── alembic/                # 数据库迁移
├── db/                     # 表模型
├── docs/                   # 阶段说明和操作手册（不随本仓库发布）
├── requirements.txt
├── rag/
│   ├── __init__.py         # 公共 API 导出
│   ├── accounts.py         # 注册和登录账号
│   ├── passwords.py        # 密码散列
│   ├── authz.py            # 库内角色；是否允许交给 pycasbin
│   ├── document_loader.py  # 文档加载（PDF/DOCX/TXT/Markdown）
│   ├── text_splitter.py    # 中文标题感知两级切分 + 章节层级状态机
│   ├── embedding.py        # 向量化（本地/API 双模式）
│   ├── pg_vector_store.py  # PostgreSQL + pgvector 向量存储
│   ├── pg_memory.py        # 产品路径的会话记忆
│   ├── object_store.py     # 上传文件的对象存储
│   ├── ingest.py           # 入库任务
│   ├── ingest_worker.py    # 入库 worker
│   ├── vector_store.py     # 旧测试仍可用的向量存储
│   ├── bm25_store.py       # BM25 词法召回（按字切词、分数归一化、纯 Python 降级）
│   ├── fusion.py           # 双路结果融合（RRF / Weighted）
│   ├── reranker.py         # LLM 精排（0-10 打分 + 理由，批量 + 容错解析）
│   ├── pipeline.py         # 检索流水线编排 + format_context（统一上下文格式）
│   ├── retriever.py        # 检索门面（默认走 Pipeline，可切纯向量）
│   ├── generator.py        # 纯 RAG 问答路径（非 Agent 版）
│   ├── agent.py            # LangChain Agent（工具注册 + 摘要中间件 + 流式）
│   ├── tools.py            # rag_retrieve 工具封装（截断保出处、not_found 信封）
│   ├── sim_tools.py        # 采购场景 6 个模拟工具（docstring 即路由）
│   ├── integrations.py     # 外部系统防腐层（mock ERP，换真实系统只改本文件）
│   └── memory.py           # 旧测试使用的会话记忆
├── test_*.py               # 流水线、记忆、入库、接口和迁移测试
└── data/                   # 运行时自动创建（已 gitignore）
    └── objects/            # 上传文件的对象存储
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

> 代码还使用 LangChain 1.x 的 `create_agent` / `SummarizationMiddleware`，若安装后导入报错，请确认 `langchain`、`langchain-openai` 已随 requirements 装好。

### 2. 配置 API

在项目根目录创建 `.env`（`api_app.py` 和 worker 会在读取配置前加载；也可以直接改 `config.py` 默认值）：

```bash
# ---- 主 LLM（问答生成，任意 OpenAI 兼容服务）----
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=sk-xxx
LLM_MODEL=deepseek-chat

# ---- Embedding（"api" 或 "local"）----
EMBEDDING_MODE=api
EMBEDDING_BASE_URL=https://api.openai-proxy.org/v1
EMBEDDING_API_KEY=sk-xxx
EMBEDDING_MODEL=text-embedding-3-small
# local 模式：EMBEDDING_MODE=local 使用 sentence-transformers
#   paraphrase-multilingual-MiniLM-L12-v2（离线可用，首次运行自动下载 ~100MB）

# ---- 摘要/压缩模型（可选；不配/占位 key 时自动降级为消息拼接）----
SUMMARY_BASE_URL=https://api.openai-proxy.org/v1
SUMMARY_API_KEY=sk-xxx
SUMMARY_MODEL=gpt-5.6-luna

# ---- Reranker 打分模型（可选；全部留空则复用主 LLM，也可单独配便宜模型）----
# RERANK_BASE_URL=
# RERANK_API_KEY=
# RERANK_MODEL=

# ---- 登录（必填 AUTH_SECRET；LOCAL_PASSWORD 是本机 local 账号的密码）----
AUTH_SECRET=至少 32 字节的随机串
LOCAL_PASSWORD=换成你自己的密码
```

各字段也可直接设成环境变量。支持的主流服务商：

| 服务商 | base_url | 推荐模型 |
|---|---|---|
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
| 通义千问 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` |
| 智谱 GLM | `https://open.bigmodel.cn/api/paas/v4` | `glm-4-flash` |
| OpenAI | `https://api.openai.com/v1` | `gpt-4o-mini` |
| 本地 Ollama | `http://localhost:11434/v1` | `qwen2.5:7b` |

数据库使用 PostgreSQL，并装好 pgvector。本机已有库时，把连接写进 `.env` 的 `DATABASE_URL`。也可以用仓库里的 `docker-compose.yml` 只启动数据库。

### 3. 启动

三个进程都要在。先装前端依赖：`cd web && npm install`。

```bash
.venv/Scripts/python.exe api_app.py
.venv/Scripts/python.exe -m rag.ingest_worker
cd web && npm run dev
```

浏览器打开 `http://127.0.0.1:5173`。接口说明在 `http://127.0.0.1:8000/docs`。

`python app.py` 仍可打开旧的 Gradio 页面（`http://localhost:7860`）。它不再是主入口，采购模拟工具只留在这个旧页面上。

### 4. 使用流程

操作步骤的完整说明在项目的阶段文档里（不随本仓库发布）。后续加功能时改那一份，避免另写一份把现有入口漏掉。

1. 打开页面先登录。第一次启动会准备账号 `local`，密码是上面的 `LOCAL_PASSWORD`。也可以注册；新注册的人默认不能创建知识库。
2. 知识库页选择或创建库。创建人进入该库的「管理员」。
3. 文档页上传 PDF / DOCX / TXT / Markdown，看版本和入库任务。同一文件名再次上传是新版本。
4. 对话页新建会话后提问。回答按段出现；知识库没有命中时标明未找到。提问只检索当前选中的库。复盘页看这一次的召回和移交。
5. 权限页按当前库改角色、把人放进角色。只读能提问、能看复盘，默认不能上传。

## 配置说明

所有可调参数集中在 `config.py`，按数据类分块（环境变量覆盖默认值）：

| 配置块 | 关键项（默认值） | 含义 |
|---|---|---|
| `LLMConfig` | `temperature=0.3`, `max_tokens=2048` | 问答主模型；偏低温度减少胡编 |
| `EmbeddingConfig` | `mode="api"` | 向量化后端：`api` / `local` |
| `SummaryConfig` | — | 独立的摘要压缩模型（与主 LLM 分离） |
| `SplitConfig` | `chunk_size=500`, `chunk_overlap=50` | 切分窗口 |
| `RetrieveConfig` | `top_k=3` | **最终喂给模型的上下文 K** |
| `RecallConfig` | `top_k=20`, `use_bm25=True`, `fusion="weighted"`, `bm25_weight=0.6`, `rrf_k=60` | 第一层召回：宁多勿漏；采购场景 BM25 权重略高（编码/型号精确词更可信） |
| `RerankConfig` | `enabled=True`, `candidate_k=10`, `batch_size=8`, `temperature=0`, `retries=1` | 第二层精排：召回池截前 10 打分，控成本；留空复用主 LLM |
| `FilterConfig` | `min_score=0.7`, `max_tokens=1200`, `fallback_top_k=3` | 第三层筛选：0.7 ≈ 原分 7 分"直接回答/高度相关"档；预算满即止；清空则兜底 top3 |

三层 K 的分工：**召回 K 保覆盖率、候选 K 控精排成本、上下文 K 保干净省 token**——采购问答推荐组合为"召回 20 → 精排前 10 → 上下文 3"。

## 检索细节速览

`Pipeline.run()` 严格按四步执行：**Step1 召回**（向量∥BM25 各取 20 → 融合去重）→ **Step2 元数据白名单过滤** →（候选截前 10）→ **Step3 LLM 精排** → **Step4 阈值(0.7) + Token 预算(1200)**（清空则兜底 3 条）→ 返回上下文 K=3。

- **文本切分**：标题行先切节、节内按中文句读递归切分（`separators` 优先级链 + `keep_separator="end"` 保住句末标点）；每块携带 `chapter / section` 层级元数据，供白名单过滤、引用标注与重排使用；支持"无显式章"文档的编号推断。
- **BM25 切词**：连续 ASCII 字母/数字保整 + 单汉字成词（刻意不用 jieba）——`"RAG检索QA-2026" → ["rag","检","索","qa","2026"]`，不另装分词库也能精确命中编码；分数 max 归一化到 0~1。
- **融合**：`weighted`（默认，双路各自 min-max 后加权，同块命中取 max）或 `rrf`（只认排名 `Σ1/(k+rank)`，抗分数尺度差异）；任一路为空自动退化为另一路。
- **分数量纲统一**：向量 `1-dist`、BM25 max 归一化、RRF 有界、精排 `/10` —— 全部收敛到 0~1，`min_score` 阈值因此可跨阶段生效。
- **Reranker 容错**：JSON 解析四级容错（直接解析 → 剥代码围栏 → 正则提取 → 整批 0 分）；数量不符自动补齐（宁可 0 分不索引错位）；单批失败重试后仍失败则 0 分保序，链路永不中断。
- **工具层防爆**：`max_top_k` 钳制条数、`min_score` 过滤、`max_content` 截断——截断前先把 `[章节]` 标注放到正文最前（"出处信息绝不丢"）；空结果返回 `{"not_found": true}` 信封。
- **记忆压缩**：溢出历史交给独立摘要模型 LLM 压缩（旧摘要折入新摘要，"摘要的摘要"），原文移入 `raw_messages` 归档表可完整还原；未配置模型自动降级为拼接。
- **健壮性**：重资源全部懒加载；BM25 无包 / 摘要无模型 / 流式中断 / 融合单路 / 编码 UTF-8→GBK / 检索全链路，每处都有降级兜底。

## 测试

```bash
.venv/Scripts/python.exe -m pytest
```

流水线单测使用 stub，不访问模型。库表和接口测试使用单独的 `rag_test`，不会写入开发库。

### 压测与功能回归

```bash
# 压测：并发 1/5/10/20/50，记录 P50/P95/P99 与吞吐
.venv/Scripts/python.exe -m bench.load --concurrency 5 --rounds 3 --only ask

# 拆每一步耗时（从 trace 读，按角色归类）
.venv/Scripts/python.exe -m bench.breakdown

# 接口层功能回归（覆盖登录、库、文档、版本、标签、对比、会话管理）
.venv/Scripts/python.exe -m bench.smoke

# 只跑不调模型的项（CI 用）
.venv/Scripts/python.exe -m bench.smoke --kb <id> --no-model
```

### CI

`.github/workflows/ci.yml` 三道门：pytest + 前端测试、功能回归、评测计数。全部不需要真实模型密钥——嵌入走 `EMBEDDING_MODE=stub`，精排在这些步骤关掉，问答项跳过。

## 技术栈

| 组件 | 选型 |
|---|---|
| Web 界面 | Vue 3（当前页面）；FastAPI（接口）；Gradio（旧入口） |
| 登录 | fastapi-users：密码散列、数据库令牌、重置口令。账号仍是现有的 `app_user` |
| 权限 | pycasbin：每个库的角色和勾选仍写在本库的表里，每次请求装进内存再判断 |
| Agent 框架 | LangChain 1.x `create_agent` + `SummarizationMiddleware` |
| LLM | OpenAI 兼容 API（DeepSeek / 通义千问 / GLM / OpenAI / Ollama 可换） |
| Embedding | `text-embedding-3-small`（API）/ `paraphrase-multilingual-MiniLM-L12-v2`（本地） |
| 向量数据库 | PostgreSQL + pgvector（产品路径）。Chroma 只留给不连数据库的旧测试 |
| 词法检索 | rank_bm25（含纯 Python 降级） |
| PDF 解析 | pdfplumber |
| 对话记忆 | PostgreSQL（产品路径）。SQLite 实现仍留给旧测试 |
