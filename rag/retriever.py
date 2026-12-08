"""
检索模块

检索是 RAG 中"R"（Retrieval）的核心：
    用户提问 -> 问题向量化 -> 在向量库中找最相似的文本块

本模块把 Embedding 和 VectorStore 串起来，
对外提供简洁的 retrieve() 接口，并支持 LangChain Tool 风格的封装。

分层检索（三层 K）：
    默认走混合检索流水线 Pipeline：召回(BM25+向量) -> 融合去重 -> Reranker 精排 -> 阈值+Token 预算
    传入 use_pipeline=False 时退化为"纯向量 top_k"的简单模式（老行为）。
"""

from typing import List

from config import config
from .embedding import EmbeddingModel
from .pipeline import Pipeline
from .vector_store import VectorStore, SearchResult


class Retriever:
    """检索器：根据用户问题检索相关文档片段"""

    def __init__(self, embedding_model: EmbeddingModel, vector_store: VectorStore, bm25_store=None):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.bm25_store = bm25_store
        self._pipeline = None

    def _get_pipeline(self) -> Pipeline:
        """延迟创建三层 K 流水线"""
        if self._pipeline is None:
            self._pipeline = Pipeline(self.vector_store, bm25_store=self.bm25_store)
        return self._pipeline

    def retrieve(self, query: str, top_k: int = None, use_pipeline: bool = True) -> List[SearchResult]:
        """检索与问题最相关的文本块

        参数:
            query:   用户的问题
            top_k:   返回的文本块数量（默认用配置中的值）
            use_pipeline: True=三层流水线（召回/重排/Token 预算），False=纯向量 top_k

        返回:
            SearchResult 列表，按相关度从高到低排序
        """
        if top_k is None:
            top_k = config.retrieve.top_k

        if use_pipeline:
            # 三层流水线：向量+BM25 召回 -> Reranker 精排 -> 阈值 + Token 预算
            return self._get_pipeline().run(query, top_k=top_k)

        # 老路径：纯向量检索（测试/教学/无 reranker 环境可用）
        query_vector = self.embedding_model.embed_query(query)
        return self.vector_store.search(query_vector, top_k=top_k)

    def retrieve_with_context(self, query: str, top_k: int = None):
        """检索并直接返回格式化好的上下文文本和来源信息

        返回:
            context:    拼接好的参考文本（喂给大模型用）
            sources:    引用来源列表
            results:    原始检索结果（含分数）
        """
        results = self.retrieve(query, top_k)

        if not results:
            return "", [], []

        from .pipeline import format_context

        context, sources = format_context(results)
        return context, sources, results

    def to_tool(self, max_top_k: int = 5, min_score: float = 0.0, max_content: int = 500,
                pipeline_top_k: int = None):
        """返回 LangChain Tool 风格的检索工具

        参数:
            max_top_k:   单次检索最大返回条数（限制在 3-5，防止上下文过长）
            min_score:   相似度阈值，低于该值的片段会被过滤（0 表示不过滤）
            max_content: 单条内容最大字符数，超出部分截断
            pipeline_top_k: 传给三层流水线的上下文 K（None = 走 config.retrieve.top_k）
        """
        from .tools import create_retrieval_tool
        return create_retrieval_tool(
            self,
            max_top_k=max_top_k,
            min_score=min_score,
            max_content=max_content,
            pipeline_top_k=pipeline_top_k,
        )

    def trace_steps(self):
        """最近一次流水线记下的复盘。服务带回来的优先。还没检索过就是空。"""
        recorded = getattr(self, "recorded_trace", None)
        if recorded:
            return recorded
        pipeline = self._pipeline
        if pipeline is None:
            return None
        return getattr(pipeline, "last_trace", None)
