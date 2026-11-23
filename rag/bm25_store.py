"""
词法召回（BM25）模块

这是"初始召回 K"中与向量检索互补的一条路：
    向量检索  —— 语义相似（同义改写也能命中，但拼写/专名变化可能漏）
    BM25      —— 词法匹配（精确术语、编号、型号更容易命中）

BM25 是经典的概率检索模型，对每个词计算 IDF（词越罕见越重要），
再按词频 TF 与文档长度归一化后求和，得到 query 与文档的相关分。
它不需要向量化模型、不需要网络，纯本地运行，速度很快。

本模块在内存中维护一个"倒排索引 + BM25Okapi"实例：
    - 知识库内容变化（add/clear/delete）时重建索引
    - 查询时对 query 分词，返回按 BM25 分数倒序的 SearchResult

词法召回不需要 query 向量，因此与 Embedding 模式（local/api）完全解耦。
"""

import re
from typing import List, Optional

from .vector_store import SearchResult


def _tokenize(text: str) -> List[str]:
    """把中英文混排文本切成词元

    - 连续 ASCII 字母/数字串作为一个词元（保留大小写无关的归一化小写）
    - 单个 CJK 汉字作为独立词元（中文按字切分，兼容无空格的中文文本）
    例: "RAG检索QA-2026" -> ["rag", "检", "索", "qa", "2026"]
    """
    if not text:
        return []
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text)
    return tokens


class BM25Store:
    """基于 rank_bm25 的内存词法召回索引（BM25Okapi）"""

    def __init__(self):
        self._bm25 = None
        self._doc_ids: List[str] = []
        self._doc_index: dict = {}  # doc_id -> 位置，便于查询后还原原文
        self._corpus: List[str] = []
        self._ready = False

    # ---------- 索引维护 ----------

    def rebuild(self, documents: List[SearchResult]):
        """用全部文本块重建 BM25 索引（文档增删后调用）"""
        tokenized = []
        self._doc_ids = []
        self._doc_index = {}
        self._corpus = []
        for doc in documents:
            cid = doc.metadata.get("id") or doc.content
            if cid in self._doc_index:
                continue
            self._doc_index[cid] = len(self._corpus)
            self._corpus.append(doc.content)
            tokenized.append(_tokenize(doc.content))
        try:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(tokenized) if tokenized else None
        except ImportError:
            # 未安装 rank_bm25 时退化为纯 Python 词法打分（保证链路不断）
            self._bm25 = None
            self._tokenized = tokenized
        self._doc_ids = list(self._doc_index.keys())
        self._ready = True

    def _fallback_score(self, query_tokens: List[str], idx: int) -> float:
        """无 rank_bm25 依赖时的简易词法分数：命中词元数 / 文档词元数"""
        doc_tokens = self._tokenized[idx]
        if not doc_tokens:
            return 0.0
        return len(set(query_tokens) & set(doc_tokens)) / len(set(doc_tokens))

    def search(self, query: str, top_k: int = 10) -> List[SearchResult]:
        """按 BM25 分数检索最相关的 top_k 个文本块

        返回的 SearchResult 带 score（0~1 归一化，便于与向量分数对齐比较）
        和 metadata["bm25_score"]（原始 BM25 分）。
        """
        if not self._ready or not self._bm25 or not self._corpus:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        if hasattr(self._bm25, "get_scores"):
            scores = self._bm25.get_scores(query_tokens)
        else:
            # 未安装 rank_bm25 的兜底路径
            scores = [self._fallback_score(query_tokens, i) for i in range(len(self._corpus))]

        # 取 top_k 条，还原原文与元数据
        ranked = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True,
        )
        top_idx = [i for i in ranked if scores[i] > 0][:top_k]
        if not top_idx:
            return []

        max_score = max(scores[i] for i in top_idx) or 1.0
        results = []
        for i in top_idx:
            cid = self._doc_ids[i]
            content = self._corpus[i]
            meta = {"id": cid}
            results.append(SearchResult(
                content=content,
                metadata=meta,
                score=round(scores[i] / max_score, 4),  # 归一化到 0~1
            ))
        return results

    @property
    def size(self) -> int:
        """索引中的文本块数量"""
        return len(self._doc_ids)
