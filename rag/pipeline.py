"""
RAG 检索流水线（Pipeline）—— 三层 K 的核心实现

把"用户问题 -> 喂给大模型的上下文"拆成清晰的四步，每步各司其职：

    Step 1  初始召回 K（宁多勿漏）
            向量检索 + BM25 词法检索 并行召回，两条路各取 recall_k 个候选，
            融合成候选池（RRF / 加权归一化），再按 chunk_id 去重。
            这一步的目标是"不漏掉关键资料"。

    Step 2  合并候选、去重、元数据过滤
            融合后的候选池按 source/章节 等元数据做白名单过滤
            （可选的业务规则，如"只查某份制度/某章"）。

    Step 3  Reranker 精排（把真正相关的排前面）
            用打分 LLM 对候选池逐条判断"能否回答问题"，按精排分降序。
            这一步的目标是修正向量/词法召回的误排，让真正相关的靠前。

    Step 4  分数阈值 + Token Budget（少而准）
            先按精排分数阈值砍掉不相关的，再按 Token 预算从高到低截断，
            确保真正进入 LLM 上下文的证据少而准、不超窗口。

对外只暴露 run() 一个入口；retrieve() / to_tool() / 上下文拼接
都基于它的输出。支持精确检索模式（候选直接过滤，不再额外打分）。
"""

from typing import List, Optional

from config import config
from .bm25_store import BM25Store
from .fusion import fuse_results
from .reranker import LLMReranker
from .tools import cite
from .vector_store import SearchResult, VectorStore


class Pipeline:
    """四步检索流水线：召回 -> 过滤 -> 精排 -> Token 预算"""

    def __init__(
        self,
        vector_store: VectorStore,
        reranker: Optional[LLMReranker] = None,
        bm25_store: Optional[BM25Store] = None,
    ):
        self.vector_store = vector_store
        # 默认组件按需延迟创建（避免构造即联网/加载模型）
        self.reranker = reranker
        self.bm25_store = bm25_store

    def run(self, query: str, top_k: int = None) -> List[SearchResult]:
        """执行完整检索流水线，返回按相关度倒序的文本块

        参数:
            query:  用户问题
            top_k:  最终返回的条数（上下文 K，默认 config.retrieve.top_k）

        返回:
            SearchResult 列表。已做重排与 Token 预算截断，
            可直接拼接成上下文或转成统一工具输出。
        """
        candidates = self._recall(query)
        vector_hits = [_item(res, score=res.score) for res in getattr(self, "_vector_hits", [])]
        lexical_hits = [_item(res, score=res.score) for res in getattr(self, "_lexical_hits", [])]
        fused_hits = [_item(res, fusion_score=res.score) for res in candidates]

        if not candidates:
            self.last_trace = {
                "recall": {"vector": vector_hits, "lexical": lexical_hits},
                "fused": fused_hits,
                "reranked": [],
                "dropped": [],
                "context": [],
                "not_found": True,
            }
            return []

        # 召回池较大时，先截断到 candidate_k 再送精排：控制 LLM 打分成本
        candidate_k = getattr(config.rerank, "candidate_k", None)
        pool = candidates
        if candidate_k and len(pool) > candidate_k:
            pool = pool[:candidate_k]

        ranked = self._rerank(query, pool)
        final = self._filter(ranked, top_k=top_k)
        self.last_trace = {
            "recall": {"vector": vector_hits, "lexical": lexical_hits},
            "fused": fused_hits,
            "reranked": [_item(res, rerank_score=res.score) for res in ranked],
            "dropped": _threshold_drops(ranked, final),
            "context": [_item(res) for res in final],
            "not_found": len(final) == 0,
        }
        return final

    def _recall(self, query: str) -> List[SearchResult]:
        """召回 + 融合：向量与 BM25 并行取回候选，去重后按融合分倒序"""
        recall_k = config.recall.top_k

        # 1. 向量召回（用 vector_store 自带的 embedding，不重复创建模型实例）
        vs = self.vector_store
        if getattr(vs, "embedding_model", None) is not None:
            query_vector = vs.embedding_model.embed_query(query)
        else:
            from .embedding import EmbeddingModel
            query_vector = EmbeddingModel().embed_query(query)
        vector_results = vs.search(query_vector, top_k=recall_k)

        bm25_results: List[SearchResult] = []
        if config.recall.use_bm25:
            bm25 = self._get_bm25()
            if bm25 is not None:
                bm25_results = bm25.search(query, top_k=recall_k)

        fused = fuse_results(
            vector_results,
            bm25_results,
            method=config.recall.fusion,
            rrf_k=config.recall.rrf_k,
            bm25_weight=config.recall.bm25_weight,
        )
        filtered = self._meta_filter(fused)
        self._vector_hits = list(vector_results)
        self._lexical_hits = list(bm25_results)
        return filtered

    def _get_bm25(self) -> Optional[BM25Store]:
        """延迟构建 BM25 索引：仅在首次需要词法召回时全量取回一次"""
        if self.bm25_store is None:
            all_docs = self.vector_store.get_all()
            if not all_docs:
                return None
            store = BM25Store()
            store.rebuild(all_docs)
            self.bm25_store = store
        if self.bm25_store.size == 0:
            return None
        return self.bm25_store

    def _meta_filter(self, results: List[SearchResult]) -> List[SearchResult]:
        """按元数据白名单过滤候选（配置为空 = 不过滤）"""
        allow_sources = config.recall.allow_sources
        allow_chapters = config.recall.allow_chapters
        if not allow_sources and not allow_chapters:
            return results
        filtered = []
        for res in results:
            src = res.metadata.get("source", "")
            chapter = res.metadata.get("chapter", "")
            if allow_sources and src not in allow_sources:
                continue
            if allow_chapters and chapter not in allow_chapters:
                continue
            filtered.append(res)
        return filtered

    def _rerank(self, query: str, candidates: List[SearchResult]) -> List[SearchResult]:
        """Reranker 精排：按'能否回答问题'重新排序候选"""
        if not config.rerank.enabled:
            return candidates
        if self.reranker is None:
            self.reranker = LLMReranker()
        return self.reranker.rerank(query, candidates)

    def _filter(self, ranked: List[SearchResult], top_k: Optional[int] = None) -> List[SearchResult]:
        """分数阈值 + Token 预算：砍掉不相关、截断过长上下文"""
        if not ranked:
            return []

        # 1. 分数阈值过滤
        min_score = config.filter.min_score
        kept = [r for r in ranked if r.score >= min_score] if min_score > 0 else list(ranked)

        # 2. Token 预算：按分数从高到低累加，超出预算的丢弃
        budget = config.filter.max_tokens
        budgeted = []
        used = 0
        for res in kept:
            cost = self._estimate_tokens(res.content)
            if used + cost > budget and budgeted:
                break  # 预算已满，其余（分数更低）不再考虑
            budgeted.append(res)
            used += cost

        # 3. 阈值+预算把候选全删光时：兜底保留原精排结果的前 fallback_top_k 条，
        #    保证上层永远有上下文可用（宁可宽松也不让 RAG 无米下锅）
        if not budgeted and ranked:
            budgeted = ranked[: config.filter.fallback_top_k]

        # 4. 应用调用方的上下文 K（在预算内取 top_k）
        k = top_k or config.retrieve.top_k
        return budgeted[:k]

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """粗略估算 token 数：中文约 1 字 ~1 token，英文约 4 字符 ~1 token"""
        if not text:
            return 0
        cn = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other = len(text) - cn
        return cn + max(1, round(other / 4))


def _item(res, **extra) -> dict:
    item = {
        "id": str(res.metadata.get("id") or ""),
        "source": str(res.metadata.get("source") or ""),
        "content": res.content[:240],
        "chapter": str(res.metadata.get("chapter") or ""),
    }
    page = res.metadata.get("page")
    if page not in (None, ""):
        item["page"] = page
    item.update(extra)
    return item


def _threshold_drops(ranked: List[SearchResult], kept: List[SearchResult] | None = None) -> list:
    min_score = config.filter.min_score
    if min_score <= 0:
        return []
    kept_ids = {str(res.metadata.get("id") or "") for res in (kept or [])}
    return [
        _item(res, score=res.score, reason="threshold")
        for res in ranked
        if res.score < min_score and str(res.metadata.get("id") or "") not in kept_ids
    ]


def format_context(results: List[SearchResult]) -> tuple:
    """把流水线产出的 SearchResult 拼成统一的 (context, sources) 元组

    每段加【参考片段N】（来源：xxx；章节）前缀，来源列表去重保序。
    供 Generator / tools 复用，保证两边拼出的上下文格式一致。
    """
    context_parts = []
    sources = []
    for i, res in enumerate(results, 1):
        label = cite(res.metadata)
        prefix = f"【参考片段{i}】（来源：{label}）"
        context_parts.append(f"{prefix}\n{res.content}")
        if label not in sources:
            sources.append(label)
    context = "\n\n".join(context_parts)
    return context, sources
