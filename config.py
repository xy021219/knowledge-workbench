"""
RAG 知识库问答系统 - 全局配置

所有可调参数集中在这里，方便统一管理。
修改配置后重启程序即可生效。
"""

from dataclasses import dataclass, field
from pathlib import Path
import os


@dataclass
class LLMConfig:
    """大语言模型配置（兼容 OpenAI 接口格式）

    支持所有兼容 OpenAI Chat Completions API 的服务商：
    - OpenAI:       https://api.openai.com/v1
    - DeepSeek:     https://api.deepseek.com/v1
    - 通义千问:      https://dashscope.aliyuncs.com/compatible-mode/v1
    - 智谱 GLM:     https://open.bigmodel.cn/api/paas/v4
    - 本地 Ollama:   http://localhost:11434/v1

    使用前请将 api_key 改为你自己的密钥。
    也可以通过环境变量 LLM_API_KEY 覆盖。
    """
    base_url: str = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    api_key: str = os.getenv("LLM_API_KEY", "sk-your-api-key-here")
    model: str = os.getenv("LLM_MODEL", "deepseek-chat")
    temperature: float = 0.3       # 问答场景偏低温度，减少胡编
    max_tokens: int = 2048


@dataclass
class EmbeddingConfig:
    """向量化模型配置

    两种模式：
      1. local  —— 使用 sentence-transformers 本地模型，无需 API，离线可用
                   首次运行会自动下载模型（约 100MB）
      2. api    —— 使用 OpenAI 兼容的 Embedding API，速度快但需要联网

    实习生建议先用 local 模式跑通流程，再按需切换。
    """
    mode: str = os.getenv("EMBEDDING_MODE", "api")  # "local"、"api" 或 "stub"

    # local 模式：sentence-transformers 模型名
    # paraphrase-multilingual-MiniLM-L12-v2 支持中文，体积小，速度快
    local_model: str = "paraphrase-multilingual-MiniLM-L12-v2"

    # api 模式
    api_base_url: str = os.getenv("EMBEDDING_BASE_URL", "https://api.openai-proxy.org/v1")
    api_key: str = os.getenv("EMBEDDING_API_KEY", "sk-your-api-key-here")
    api_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    # 向量列的维度必须和模型一致，整列只有一种维度。
    # 默认 1536 对应 text-embedding-3-small；本地 MiniLM 是 384。
    # 改这个值要新写迁移并整库重新入库，不能在同一列里混两种模型。
    dimensions: int = int(os.getenv("EMBEDDING_DIM", "1536"))

    # 失败重试次数。嵌入调用是幂等的，重试一次没有副作用。
    # 压测发现嵌入接口在并发下偶尔会在 TLS 握手阶段断连（10 线程 50 次里 1 次），
    # 这不是本项目能改的，靠重试扛过去。0 表示不重试。
    retries: int = int(os.getenv("EMBEDDING_RETRIES", "1"))


@dataclass
class SummaryConfig:
    """上下文压缩模型配置（SummarizationMiddleware 用）

    对话历史过长时，用独立的压缩模型把早期消息压成摘要，
    防止上下文窗口被历史对话撑爆。
    """
    api_key: str = os.getenv("SUMMARY_API_KEY", "sk-your-api-key-here")
    base_url: str = os.getenv("SUMMARY_BASE_URL", "https://api.openai-proxy.org/v1")
    model: str = os.getenv("SUMMARY_MODEL", "gpt-5.6-luna")


@dataclass
class SplitConfig:
    """文档切分配置

    chunk_size:    每个文本块的最大字符数
    chunk_overlap: 相邻块之间的重叠字符数（保证上下文连贯）
    """
    chunk_size: int = 500
    chunk_overlap: int = 50


@dataclass
class RetrieveConfig:
    """检索配置

    top_k 是最终交付给上层（拼 prompt / Agent Tool）的"上下文 K"。
    内部的三层流水线（召回 -> 重排 -> 筛选）各自有独立的 K / 预算配置，
    见 RecallConfig / RerankConfig / FilterConfig。

    采购问答场景推荐：召回 20 -> 精排前 10 -> 上下文 3（少而准、成本低）。
    """
    top_k: int = 3  # 最终进入上下文的文本块数（上下文 K）


@dataclass
class RecallConfig:
    """初始召回配置（第一层 K：宁多勿漏）

    混合检索：向量召回 + BM25 词法召回 融合成候选池。
    采购场景对物料编码/型号/编号这类"精确词"更敏感，BM25 词法匹配置信度更高，
    故默认 fusion="weighted" + bm25_weight=0.6（词法权重略高于语义）。
    候选池会先按 chunk_id 去重，再做元数据过滤（可选按来源 / 章节白名单），
    最后交给 reranker 精排。
    """
    top_k: int = 20          # 单路（向量 / BM25）召回的候选数量
    use_bm25: bool = True    # 是否启用 BM25 词法召回（False 则纯向量）
    bm25_weight: float = 0.6 # weighted 融合时 BM25 的权重（向量 = 1 - bm25_weight）
    rrf_k: int = 60          # RRF 融合常数（仅当 fusion="rrf" 时使用）
    fusion: str = "weighted" # "rrf"（只看排名）或 "weighted"（加权归一化，可调权重）
    min_score: float = 0.0   # 召回阶段的相似度下限（0 表示不过滤）
    allow_sources: tuple = ()    # 元数据白名单：只保留这些来源（空 = 不过滤）
    allow_chapters: tuple = ()   # 元数据白名单：只保留这些章节（空 = 不过滤）


@dataclass
class RerankConfig:
    """Reranker 精排配置（第二层 K：把真正匹配的排前面）

    纯 LLM API rerank：把 query + 候选片段交给一个"打分 LLM"，
    让它对每条候选输出 0~10 的打分与理由，再按分数精排。
    复用主 LLM 的 OpenAI 兼容端点，不引入额外 Python 依赖。

    candidate_k：送入精排的候选上限（在召回池内取融合分最高的前 N 条），
    采购场景设 10——兼顾"多步骤低成本"与 reranker 排序质量。

    Rerank LLM 与主 LLM 共用同一 base_url/api_key（RERANK_* 为空时），
    也可以单独配置一个更便宜的模型做打分（如 deepseek-chat）。
    """
    api_key: str = os.getenv("RERANK_API_KEY", "")
    base_url: str = os.getenv("RERANK_BASE_URL", "")
    model: str = os.getenv("RERANK_MODEL", "")       # 留空 = 用主 LLM 的模型
    temperature: float = 0.0                          # 打分要稳定，温度设 0
    max_tokens: int = 512
    batch_size: int = 10     # 每批给 LLM 打分的候选数（避免超长）
    # 恰好等于 candidate_k 默认值 10：10 条候选一次打完，只走一次模型往返。
    # 原来是 8，10 条要分两批，白多一次往返——压测拆耗时发现检索占 76%，
    # 其中精排的两次调用是大头，所以改成一批。
    candidate_k: int = 10    # 送入精排的候选上限（召回池先截前 N 再打分）
    # 关掉精排的环境变量。CI 里没有真实 LLM，用 `RERANK_ENABLED=0` 让它跳过，
    # 这样检索链路仍完整（召回、融合、白名单、阈值、预算都在），只是不打分。
    enabled: bool = os.getenv("RERANK_ENABLED", "1") != "0"  # False = 跳过精排，直接按召回分数排序
    retries: int = 1         # 单批打分失败后的重试次数（0 = 不重试）


@dataclass
class FilterConfig:
    """精排后的筛选配置（第三层 K：少而准的上下文）

    精排后按分数阈值过滤，再按 Token 预算从高到低截断，
    确保真正喂给大模型的上下文少而准，不会撑爆上下文窗口。

    min_score 基于 0~1 归一化精排分：0.7 对应原分 7 分
    （"片段直接回答 / 高度相关"档），采购场景要求相关性更高。
    """
    min_score: float = 0.7    # 重排分数阈值：低于该值的候选被丢弃（0 = 不过滤）
    max_tokens: int = 1200    # Token 预算：喂给大模型的上下文总 token 上限
    fallback_top_k: int = 3   # 过滤后为空时兜底保留的条数（避免"无上下文可用"）


@dataclass
class McpConfig:
    """本机 MCP 服务。只监听 127.0.0.1，端口可用 MCP_PORT 覆盖。"""
    port: int = int(os.getenv("MCP_PORT", "8765"))


@dataclass
class RouteConfig:
    """协调者分流用的模型。未单独配置时与主回答相同，调用点只读这一套。"""
    api_key: str = os.getenv("ROUTE_API_KEY") or os.getenv("LLM_API_KEY", "sk-your-api-key-here")
    base_url: str = os.getenv("ROUTE_BASE_URL") or os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    model: str = os.getenv("ROUTE_MODEL") or os.getenv("LLM_MODEL", "deepseek-chat")


@dataclass
class AgentBudgetConfig:
    """核对和回答短文的 Token 上限。检索四步的 K 和 filter.max_tokens 不在这里。"""
    compose_max_tokens: int = 600
    checker_max_tokens: int = 800
    step_timeout_seconds: float = 30
    model_retries: int = 1
    segment_limit: int = 3  # 一次提问最多查几份点名的当前文档。不管四步的上下文 K
    query_max_chars: int = 400  # 模型给的检索问句最长多少字，超了直接拒绝，不截断
    top_k_max: int = 5  # 模型给的 top_k 上限，和工具层封顶一致，不放宽
    # 摘要模型不可用时的降级上限。逐条截断后再拼，避免把长段原文搬进摘要。
    summary_line_chars: int = 80  # 降级摘要里每条消息最多留几个字
    summary_max_chars: int = 400  # 降级摘要总长上限


@dataclass
class QueryVariantConfig:
    """检索前的问句变体。默认全关，只看评测数字决定打开哪一项。

    这里只管在调用流水线之前多产生几个问句字符串。四步的召回、精排、阈值、
    预算和上下文 K 不在这里，也不因为变体变多而放大。

    四个开关可以从环境变量打开，方便在页面上验证而不改代码：
    QUERY_VARIANT、QUERY_VARIANT_REWRITE、QUERY_VARIANT_MULTI、QUERY_VARIANT_STEP_BACK。
    只有值 1 算打开，其它一律当关闭。
    """
    enabled: bool = False        # 总开关。关闭时原句是唯一问句
    rewrite: bool = False        # 把口语问句收成更接近章节标题的一句
    multi: bool = False          # 同一意图的有限个问句各跑一次四步
    step_back: bool = False      # 先问一句更泛的概念句，再和原句一起检索
    multi_limit: int = 3         # 一次提问最多几个问句，含原句
    step_back_text: str = ""     # 泛化问句。留空则由 route 模型生成
    rewrite_max_chars: int = 60  # 改写结果超过这个长度就当失败，退回原句
    # 构造时是否读环境变量。评测要显式指定开关，所以传 False 关掉这一层。
    from_env: bool = True

    def __post_init__(self):
        """从环境变量补上开关。字段默认值是关闭，这里只在环境显式为 1 时打开。"""
        if not self.from_env:
            return
        for field, name in (
            ("enabled", "QUERY_VARIANT"),
            ("rewrite", "QUERY_VARIANT_REWRITE"),
            ("multi", "QUERY_VARIANT_MULTI"),
            ("step_back", "QUERY_VARIANT_STEP_BACK"),
        ):
            if os.getenv(name) == "1":
                setattr(self, field, True)


@dataclass
class AppConfig:
    """应用总配置"""
    # 开发库。测试必须用 TEST_DATABASE_URL，不能和这个库同名。
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://rag:rag@localhost:5432/rag",
    )
    test_database_url: str = os.getenv(
        "TEST_DATABASE_URL",
        "postgresql+psycopg://rag:rag@localhost:5432/rag_test",
    )

    # 数据存储目录
    data_dir: Path = field(default_factory=lambda: Path("./data"))
    vector_db_dir: Path = field(default_factory=lambda: Path("./data/vector_db"))
    upload_dir: Path = field(default_factory=lambda: Path("./data/uploads"))
    object_dir: Path = field(default_factory=lambda: Path("./data/objects"))

    llm: LLMConfig = field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    summary: SummaryConfig = field(default_factory=SummaryConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    retrieve: RetrieveConfig = field(default_factory=RetrieveConfig)
    recall: RecallConfig = field(default_factory=RecallConfig)
    rerank: RerankConfig = field(default_factory=RerankConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)
    mcp: McpConfig = field(default_factory=McpConfig)
    route: RouteConfig = field(default_factory=RouteConfig)
    agent: AgentBudgetConfig = field(default_factory=AgentBudgetConfig)
    query_variant: QueryVariantConfig = field(default_factory=QueryVariantConfig)

    def ensure_dirs(self):
        """确保所有数据目录存在"""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.vector_db_dir.mkdir(parents=True, exist_ok=True)
        self.object_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)


# 全局配置实例 —— 其他模块直接 import 使用
config = AppConfig()
