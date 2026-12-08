"""
向量化模块

Embedding 是 RAG 的核心概念之一：
    把文本转成一组浮点数向量，让"语义相近"的文本在向量空间中距离也近。
    这样用户提问后，我们就能通过向量距离找到最相关的文档片段。

本模块支持两种模式：
    1. local —— sentence-transformers 本地模型（默认，离线可用）
    2. api   —— OpenAI 兼容的 Embedding API（需要联网 + API Key）

两种模式对外接口完全一致，切换时只需改 config。

**API 模式必须每线程一个客户端，且关掉 keep-alive。** 本模块被 MCP 服务进程内的
多个工作线程共用（一次提问一个线程）。两层问题，都是压测才暴露的：

1. OpenAI SDK 底层的 httpx.Client 连接池不保证跨线程安全，多线程同时读写同一连接
   会抛 `ConnectError: [SSL: ...]`。→ 客户端放进 threading.local()，每线程一个。
2. 线程会被复用，客户端里的空闲连接会被对端先关掉；复用这条已死的连接同样报错
   （`SSL: UNEXPECTED_EOF_WHILE_READING`）。→ 关掉 keep-alive，每次调用新建连接。

代价是每次多一次 TLS 握手。嵌入调用本身就要几十到几百毫秒，握手的占比很小，
用「稳定」换这一点延迟是划算的。本地模式（sentence-transformers）是进程内只读推理，
共用实例没有问题。
"""

import threading
from typing import List, Optional

from config import config


class EmbeddingModel:
    """文本向量化模型，统一封装本地和 API 两种模式"""

    def __init__(self):
        self._mode = config.embedding.mode
        self._model = None  # 本地模式：单个只读模型，进程内共用
        # API 模式：每线程一个客户端。线程本地存储，不用锁，也不跨线程复用连接池。
        self._local = threading.local()

    def _ensure_model(self):
        """延迟初始化模型（首次调用时加载）"""
        if self._mode == "local":
            if self._model is not None:
                return
            from sentence_transformers import SentenceTransformer
            print(f"[Embedding] 加载本地模型: {config.embedding.local_model} ...")
            self._model = SentenceTransformer(config.embedding.local_model)
            return

        if self._mode not in ("api", "stub"):
            raise ValueError(f"未知的 embedding 模式: {self._mode}，请使用 'local'、'api' 或 'stub'")

    def _stub_vector(self, text: str) -> list[float]:
        """CI 用的确定性假向量。不联网、不加载模型，但同文本永远同向量。

        按字符散列填满 `config.embedding.dimensions`，再做 L2 归一化。
        这样「内容相近的文本」不保证相近——CI 里不验检索效果，只验链路通不通。
        真实的效果由 `test_*.py` 的桩和 `rag.eval` 负责。
        """
        import hashlib
        import math

        dim = max(int(getattr(config.embedding, "dimensions", 8) or 8), 1)
        seed = hashlib.sha256(text.encode("utf-8")).digest()
        values = []
        while len(values) < dim:
            for index in range(len(seed)):
                if len(values) >= dim:
                    break
                # 取一个在 -1..1 之间的确定性值
                values.append((seed[index] - 128) / 128.0)
            seed = hashlib.sha256(seed).digest()
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        return [value / norm for value in values]

    def _client(self):
        """本线程的 API 客户端。首次调用时建，之后复用。

        关掉 keep-alive 是压测逼出来的第二层修复：每线程一个客户端只能保证不跨线程
        共用连接，但线程会被复用，客户端里的空闲连接会被对端（嵌入接口）先关掉。
        下次再用这条已经死掉的连接，就会 `SSL: UNEXPECTED_EOF_WHILE_READING`。
        关掉 keep-alive 之后每次调用新建连接，代价是多一次握手，换来不再偶发失败。
        """
        client = getattr(self._local, "client", None)
        if client is None:
            import httpx
            from openai import OpenAI
            client = OpenAI(
                base_url=config.embedding.api_base_url,
                api_key=config.embedding.api_key,
                http_client=httpx.Client(
                    limits=httpx.Limits(max_keepalive_connections=0),
                ),
            )
            self._local.client = client
        return client

    def embed(self, texts: List[str]) -> List[List[float]]:
        """将多段文本转为向量

        参数: texts —— 文本列表
        返回: 向量列表，每个向量是一个 float 列表
        """
        self._ensure_model()

        if not texts:
            return []

        if self._mode == "local":
            # sentence-transformers 自带批处理
            vectors = self._model.encode(texts, show_progress_bar=False)
            return vectors.tolist()

        if self._mode == "stub":
            return [self._stub_vector(text) for text in texts]

        # API 模式：批量调用。客户端按线程取，不跨线程共用连接池。
        # 失败重试：嵌入是幂等的，重试没有副作用。对端在并发下偶尔断连（压测测到），
        # 重试一次几乎必然成功。重试用尽才把异常抛出去，让上层记成工具执行失败。
        attempts = max(int(getattr(config.embedding, "retries", 0) or 0), 0) + 1
        last_error: Exception | None = None
        for _ in range(attempts):
            try:
                resp = self._client().embeddings.create(
                    input=texts,
                    model=config.embedding.api_model,
                )
                break
            except Exception as exc:  # noqa: BLE001  （连接错误、超时、5xx 都在这一类）
                last_error = exc
        else:
            raise last_error if last_error else RuntimeError("嵌入调用失败")
        # 按索引排序，保证顺序一致
        return [d.embedding for d in sorted(resp.data, key=lambda x: x.index)]

    def embed_query(self, text: str) -> List[float]:
        """将单条查询文本转为向量"""
        return self.embed([text])[0]

    @property
    def dimension(self) -> Optional[int]:
        """返回向量维度（部分模型需先调用 embed 才能知道）"""
        if self._mode == "local" and self._model is not None:
            return self._model.get_sentence_embedding_dimension()
        return None
