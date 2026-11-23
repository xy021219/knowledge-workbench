"""
混合检索融合模块

把"向量召回"和"BM25 词法召回"两条路的候选合并成一个候选池，
支持两种主流融合策略：

1. RRF（Reciprocal Rank Fusion，倒数排名融合）
   只依赖两条路的"排名"，不需要分数可比较。
   每个文档的融合分 = Σ 1 / (k + rank_i)，k 为平滑常数（常用 60）。
   优点：对分数尺度不敏感，抗单路噪声；缺点：忽略具体分数高低。

2. weighted（加权归一化融合）
   先各自 min-max 归一化到 0~1，再按权重加权求和：
   score = w * vec_norm + (1-w) * bm25_norm
   优点：保留分数信息；缺点：对分数尺度/分布更敏感。

融合后输出统一的 SearchResult 列表，score 是融合后的相关度（0~1 量级），
供后续 Reranker 精排使用。
"""

from typing import Dict, List, Optional

from .vector_store import SearchResult


def _dedupe_by_id(results: List[SearchResult]) -> List[SearchResult]:
    """按 chunk_id 去重（保留第一个出现的完整内容）"""
    seen: set = set()
    out: List[SearchResult] = []
    for res in results:
        cid = res.metadata.get("id")
        if cid is None:
            continue
        if cid in seen:
            continue
        seen.add(cid)
        out.append(res)
    return out


def _normalize(results: List[SearchResult], key: str) -> Dict[str, float]:
    """把某条路的原始分 min-max 归一化到 0~1"""
    vals = [getattr(r, key) for r in results]
    lo = min(vals) if vals else 0.0
    hi = max(vals) if vals else 1.0
    if hi - lo < 1e-9:
        return {r.metadata.get("id"): 1.0 for r in results}
    return {r.metadata.get("id"): (getattr(r, key) - lo) / (hi - lo) for r in results}


def fuse_results(
    vector_results: List[SearchResult],
    bm25_results: List[SearchResult],
    method: str = "rrf",
    rrf_k: int = 60,
    bm25_weight: float = 0.5,
    top_k: Optional[int] = None,
) -> List[SearchResult]:
    """融合向量与 BM25 两条召回路的候选，返回按融合分倒序的候选池

    参数:
        vector_results: 向量召回结果（score 为相似度，越高越相关）
        bm25_results:   BM25 召回结果（score 为归一化词法分）
        method:         "rrf" 或 "weighted"
        rrf_k:          RRF 平滑常数
        bm25_weight:    weighted 模式下 BM25 的权重（向量 = 1 - bm25_weight）
        top_k:          融合后保留的候选数（None = 全部保留）

    返回:
        融合后的 SearchResult 列表。被融合的两条路中某条缺失时自动退化为另一条。
    """
    vector_results = list(vector_results)
    bm25_results = list(bm25_results)

    # 任一路为空 -> 直接退化为另一路（按原分数倒序）
    if not bm25_results:
        return vector_results[:top_k]
    if not vector_results:
        return bm25_results[:top_k]

    if method == "weighted":
        # 加权归一化融合：需要拿到两条路的原始分，逐 doc 合并
        vec_norm = _normalize(vector_results, "score")
        bm25_norm = _normalize(bm25_results, "score")
        merged: Dict[str, dict] = {}
        for r in vector_results + bm25_results:
            cid = r.metadata.get("id")
            if cid is None:
                continue
            entry = merged.setdefault(cid, {
                "content": r.content,
                "metadata": r.metadata,
                "vec": 0.0,
                "bm25": 0.0,
                "source_obj": r,
            })
            entry["vec"] = max(entry["vec"], vec_norm.get(cid, 0.0))
            entry["bm25"] = max(entry["bm25"], bm25_norm.get(cid, 0.0))
        fused = []
        for cid, entry in merged.items():
            score = (1 - bm25_weight) * entry["vec"] + bm25_weight * entry["bm25"]
            res = SearchResult(
                content=entry["content"],
                metadata=dict(entry["metadata"]),
                score=round(score, 4),
            )
            fused.append(res)
    else:
        # RRF：只用排名
        def _rank_map(results: List[SearchResult]) -> Dict[str, int]:
            return {
                r.metadata.get("id"): i + 1
                for i, r in enumerate(results)
                if r.metadata.get("id") is not None
            }

        vec_rank = _rank_map(vector_results)
        bm25_rank = _rank_map(bm25_results)
        merged = _dedupe_by_id(vector_results + bm25_results)
        fused = []
        for res in merged:
            cid = res.metadata.get("id")
            rrf_score = 0.0
            if cid in vec_rank:
                rrf_score += 1.0 / (rrf_k + vec_rank[cid])
            if cid in bm25_rank:
                rrf_score += 1.0 / (rrf_k + bm25_rank[cid])
            fused.append(SearchResult(
                content=res.content,
                metadata=dict(res.metadata),
                score=round(rrf_score, 6),
            ))

    fused.sort(key=lambda r: r.score, reverse=True)
    return fused[:top_k] if top_k else fused
